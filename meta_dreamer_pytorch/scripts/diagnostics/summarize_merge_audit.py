"""Write a reproducible audit bundle for the manually scoped merge dataset."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from label_merge_phases import match, parse_net


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总匝道汇入筛选、抽样和阶段复核审计")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--phase-labels", type=Path, required=True)
    parser.add_argument("--auto-labels", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest, rules = load(args.manifest), load(args.rules)
    samples, phases, automatic = load(args.samples), load(args.phase_labels), load(args.auto_labels)
    phase_samples = phases["samples"]
    auto_by_id = {row["sample_id"]: row for row in automatic["samples"]}
    selected_by_loc = Counter(str(row["location_id"]) for row in manifest["selected"])
    rejected_by_loc = Counter(str(row["location_id"]) for row in manifest["rejected"])
    start_lane_counts = Counter((str(row["location_id"]), row["start_lane_id"]) for row in manifest["selected"])
    phase_by_loc: dict[str, Counter] = defaultdict(Counter)
    net_cache = {}
    review = []
    for row in phase_samples:
        loc = str(row["location_id"])
        phase_by_loc[loc][row["phase_label"]] += 1
        if row["phase_label"].startswith("review_"):
            auto = auto_by_id.get(row["sample_id"], {})
            with np.load(args.data_root / row["data_path"], allow_pickle=False) as data:
                frames = data["frame"].astype(int)
                points = np.column_stack((data["xCenter"], data["yCenter"]))
                end_frame = int(frames[-1])
            loc = int(row["location_id"])
            if loc not in net_cache:
                net_cache[loc] = parse_net(args.map_dir / f"exid_loc{loc}_orig.net.xml")
            starts, ends, segment_lanes, segment_edges, *_ = net_cache[loc]
            matched_lanes, _, distances = match(points[-1:], starts, ends, segment_lanes, segment_edges)
            last_lane, last_distance = matched_lanes[0], float(distances[0])
            auxiliary = set(row.get("auxiliary_lane_chain", []))
            through = set(row.get("through_lanes_reaching_past_drop", []))
            if last_lane in auxiliary:
                end_state = "ended_on_auxiliary_chain"
            elif last_lane in through:
                end_state = "ended_on_through_lane_without_1s_tail"
            else:
                end_state = "ended_on_other_or_unclassified_lane"
            review.append({
                "sample_id": row["sample_id"], "location_id": row["location_id"],
                "recording_id": row["recording_id"], "track_id": row["track_id"],
                "start_lane_id": row["start_lane_id"],
                "corridor_entry_lane": row.get("merge_zone_entry_lane", ""),
                "auxiliary_lane_chain": " → ".join(row.get("auxiliary_lane_chain", [])),
                "lane_drop_lane": row.get("lane_drop_lane") or "",
                "reason": row["phase_label"],
                "last_observation_frame": end_frame,
                "entry_to_track_end_s": round((end_frame - row["merge_zone_entry_frame"]) / 25.0, 2) if row.get("merge_zone_entry_frame") is not None else "",
                "last_matched_lane": last_lane,
                "last_map_distance_m": round(last_distance, 3),
                "end_state": end_state,
                "suggested_check": "确认轨迹是否在观测结束前横移至可穿过 lane drop 的主路车道；若否，保留为不完整汇入样本。",
                "map_match_median_m": auto.get("map_match_median_m", ""),
            })
    phase_counts = Counter(row["phase_label"] for row in phase_samples)
    output = {
        "schema_version": 1,
        "scope": "manual-confirmed exiD ramp-to-mainline merge population",
        "inputs": {
            "manifest": str(args.manifest), "start_lane_rules": str(args.rules),
            "sample_manifest": str(args.samples), "phase_labels": str(args.phase_labels),
            "auto_labels": str(args.auto_labels),
        },
        "selection_rule": {
            "start": "vehicle starts on a user-confirmed separated on-ramp lane",
            "topology": "near the legacy event window, the track reaches the configured directed downstream main-road edge",
            "explicit_exclusion": rules.get("excluded_start_lanes", {}),
            "warning": "legacy merge_idx is only a coarse search anchor; it is not used as the final phase-completion label",
        },
        "population": {
            "selected": len(manifest["selected"]), "rejected": len(manifest["rejected"]),
            "selected_by_location": dict(sorted(selected_by_loc.items(), key=lambda x: int(x[0]))),
            "rejected_by_location": dict(sorted(rejected_by_loc.items(), key=lambda x: int(x[0]))),
            "selected_by_start_lane": {f"loc{k[0]}/{k[1]}": v for k, v in sorted(start_lane_counts.items())},
        },
        "review_sample": {
            "n": len(phase_samples), "sampling": samples["sampling"],
            "phase_schema_version": phases["schema_version"], "phase_counts": dict(sorted(phase_counts.items())),
            "phase_counts_by_location": {key: dict(value) for key, value in sorted(phase_by_loc.items(), key=lambda x: int(x[0]))},
            "needs_review": len(review),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "trajectory_selection_audit_v1.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = ["sample_id", "location_id", "recording_id", "track_id", "start_lane_id", "corridor_entry_lane",
              "auxiliary_lane_chain", "lane_drop_lane", "reason", "last_observation_frame", "entry_to_track_end_s",
              "last_matched_lane", "last_map_distance_m", "end_state", "suggested_check", "map_match_median_m"]
    with (args.output_dir / "needs_manual_review_v1.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(review)
    normal_completed = phase_counts["auxiliary_to_mainline_completed"]
    direct_completed = phase_counts["direct_mainline_entry"]
    terminal_completed = phase_counts["terminal_connector_merge_completed"]
    censored_entry = phase_counts["review_mainline_entry_observed_censored"]
    unresolved = sum(value for key, value in phase_counts.items()
                     if key.startswith("review_") and key != "review_mainline_entry_observed_censored")
    lines = [
        "# 轨迹筛选与阶段标注审计", "",
        "## 范围", "", f"- 最终候选：{len(manifest['selected'])} 条；拒绝：{len(manifest['rejected'])} 条。",
        "- 对每个确认起始 lane 分层随机抽取最多 3 条，固定随机种子后得到 55 条人工复核样本。",
        "- 此审计将旧 `merge_idx` 仅作为检索窗口，不把它作为真实汇入完成标签。", "",
        "## 筛选流程", "",
        "1. 仅保留人工确认的、从与主路分离的匝道起始 lane 出发的轨迹。",
        "2. 依据 SUMO 有向连接，验证轨迹在旧事件附近的窗口内到达该支路配置的下游目标主路 edge。",
        "3. 明确排除 loc4 的 `-1#0_0`：其连接到独立支路 `-27#1`，不属于主路汇入。",
        "4. 对抽样轨迹逐帧地图匹配；以固定辅助车道链、lane drop 和每个 loc/route 人工核验的主路 lane 集合定义阶段。尚无人工 lane 语义时，才使用可穿过 drop 的保守拓扑回退规则。", "",
        "## 结果", "",
        f"- 阶段标签：正常完成 {normal_completed}，直接进入主路 {direct_completed}，末端过渡连接完成 {terminal_completed}，已观察主路进入但稳定性被截断 {censored_entry}，未解决 {unresolved}。",
        f"- 待复核清单：`needs_manual_review_v1.csv`，共 {len(review)} 条。观测截断样本不进入需要完整汇入后窗口的高置信训练子集，但可保留其截断前状态用于表征学习。", "",
        "## 图与版本", "",
        "- 图例和配色遵循 `exid-merge-figures` skill；中英文图使用相同空间几何和编码。",
        "- 宽浅橙为固定地图汇入走廊；细橙为车辆实际汇入操作；黄色三角是 lane-drop 截止点，绿色实心圆才是经持续性验证的实际汇入完成。绿色空心圆表示已进入主路但录制结束，尚不能验证持续性。",
        "- 完整阶段定义见 `merge_phase_protocol_v1.md`。",
    ]
    (args.output_dir / "TRAJECTORY_SELECTION_AUDIT_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"selected": len(manifest["selected"]), "sampled": len(phase_samples), "needs_review": len(review)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
