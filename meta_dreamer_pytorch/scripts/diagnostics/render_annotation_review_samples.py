"""Render compact human-review contact sheets for sampled merge episodes."""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


FIGURE_TEXT = {
    "en": {
        "title": "loc{loc} · merge-phase labels (n={n})",
        "approach": "approach trajectory", "corridor": "fixed merge corridor",
        "manoeuvre": "merging manoeuvre", "mainline": "post-merge mainline",
        "entry": "corridor entry", "drop": "lane-drop deadline", "end": "actual merge end", "terminal": "terminal-connector merge", "censored": "mainline entered; observation censored",
        "readme": "Phase-labelled review sheets. Wide pale-orange path = fixed map corridor; thin orange path = vehicle-specific manoeuvre.\n",
    },
    "zh": {
        "title": "loc{loc} · 汇入阶段标注（n={n}）",
        "approach": "接近轨迹", "corridor": "固定汇入走廊",
        "manoeuvre": "实际汇入操作", "mainline": "汇入后主路",
        "entry": "进入汇入走廊", "drop": "车道缩减截止点", "end": "实际汇入完成", "terminal": "末端过渡汇入", "censored": "已进入主路；观测截断",
        "readme": "阶段标注复核图。宽浅橙线=固定地图汇入走廊；细橙线=单车实际汇入操作。\n",
    },
}


def map_lines(net_path: Path):
    root = ET.parse(net_path).getroot()
    normal, internal, lane_shapes, internal_shapes = [], [], {}, {}
    for edge in root.findall("edge"):
        dst = internal if edge.get("function") == "internal" else normal
        for lane in edge.findall("lane"):
            points = lane.get("shape", "").split()
            if len(points) >= 2:
                shape = np.asarray([[float(v) for v in p.split(",")[:2]] for p in points])
                dst.append(shape)
                if edge.get("function") != "internal":
                    lane_shapes[lane.get("id", "")] = shape
                else:
                    internal_shapes[lane.get("id", "")] = shape
    via_by_lane_pair: dict[tuple[str, str], list[np.ndarray]] = {}
    for connection in root.findall("connection"):
        source, target = connection.get("from"), connection.get("to")
        source_index, target_index = connection.get("fromLane"), connection.get("toLane")
        via = connection.get("via")
        if not all((source, target, source_index, target_index, via)):
            continue
        shape = internal_shapes.get(via)
        if shape is not None:
            via_by_lane_pair.setdefault((f"{source}_{source_index}", f"{target}_{target_index}"), []).append(shape)
    return normal, internal, lane_shapes, via_by_lane_pair


def draw_sample(ax, item: dict, data_root: Path, lines: tuple[list, list, dict[str, np.ndarray], dict], auto: dict | None = None, phase: dict | None = None) -> None:
    path = data_root / item["data_path"]
    with np.load(path, allow_pickle=False) as data:
        x, y = data["xCenter"], data["yCenter"]
        relative_merge = int(data["merge_idx_cache_relative"])
        frames = data["frame"].astype(int)
        merge_frame = int(data["merge_frame_cache"])
        context_x, context_y, context_frame = data["context_x"], data["context_y"], data["context_frame"]
    pad = 32.0
    view_x, view_y = x.copy(), y.copy()
    if phase and phase.get("lane_drop_xy"):
        drop_x, drop_y = phase["lane_drop_xy"]
        view_x = np.append(view_x, drop_x); view_y = np.append(view_y, drop_y)
    xmin, xmax, ymin, ymax = view_x.min() - pad, view_x.max() + pad, view_y.min() - pad, view_y.max() + pad
    normal, internal, lane_shapes, via_by_lane_pair = lines
    for shape in normal:
        if shape[:, 0].max() >= xmin and shape[:, 0].min() <= xmax and shape[:, 1].max() >= ymin and shape[:, 1].min() <= ymax:
            ax.plot(shape[:, 0], shape[:, 1], color="#d3dbe3", linewidth=0.45, zorder=1)
    for shape in internal:
        if shape[:, 0].max() >= xmin and shape[:, 0].min() <= xmax and shape[:, 1].max() >= ymin and shape[:, 1].min() <= ymax:
            ax.plot(shape[:, 0], shape[:, 1], color="#aab3bb", linewidth=0.35, linestyle="--", zorder=1)
    # The topology-defined merge corridor is fixed for a lane route.  It is
    # deliberately rendered independently from this vehicle's variable-time
    # merging manoeuvre below.
    if phase:
        chain = phase.get("auxiliary_lane_chain", [])
        for lane_id in chain:
            shape = lane_shapes.get(lane_id)
            if shape is not None:
                ax.plot(shape[:, 0], shape[:, 1], color="#f6bd60", linewidth=3.6, alpha=0.42, zorder=2.5)
        for source_lane, target_lane in zip(chain, chain[1:]):
            for shape in via_by_lane_pair.get((source_lane, target_lane), []):
                ax.plot(shape[:, 0], shape[:, 1], color="#f6bd60", linewidth=3.6, alpha=0.58, zorder=2.6)
    is_merge_context = context_frame == merge_frame
    ax.scatter(context_x[~is_merge_context], context_y[~is_merge_context], s=5, c="#708090", alpha=0.22, zorder=2)
    ax.scatter(context_x[is_merge_context], context_y[is_merge_context], s=7, c="#444444", alpha=0.4, zorder=2)
    auto_index = None
    if auto and auto.get("first_outer_mainroad_frame") is not None:
        found = np.flatnonzero(frames == int(auto["first_outer_mainroad_frame"]))
        if len(found):
            auto_index = int(found[0])
    phase_entry = phase_cross = None
    terminal_connector = bool(phase and phase.get("completion_type") == "terminal_connector")
    censored_entry = bool(phase and phase.get("completion_type") == "mainline_entry_censored")
    if phase:
        for field, target in (("merge_zone_entry_frame", "phase_entry"), ("mainline_cross_frame", "phase_cross")):
            value = phase.get(field)
            found = np.flatnonzero(frames == int(value)) if value is not None else []
            if len(found):
                if target == "phase_entry": phase_entry = int(found[0])
                else: phase_cross = int(found[0])
    if phase_entry is not None:
        ax.plot(x[:phase_entry + 1], y[:phase_entry + 1], color="#2171b5", linewidth=1.4, zorder=3)
        if phase_cross is not None:
            ax.plot(x[phase_entry:phase_cross + 1], y[phase_entry:phase_cross + 1], color="#f28e2b", linewidth=1.5, zorder=3)
            ax.plot(x[phase_cross:], y[phase_cross:], color="#2ca25f", linewidth=1.4, zorder=3)
        else:
            ax.plot(x[phase_entry:], y[phase_entry:], color="#f28e2b", linewidth=1.5, zorder=3)
    else:
        split = auto_index if auto_index is not None else relative_merge
        ax.plot(x[:split + 1], y[:split + 1], color="#2171b5", linewidth=1.4, zorder=3)
        ax.plot(x[split:], y[split:], color="#31a354", linewidth=1.4, zorder=3)
    ax.scatter(x[0], y[0], marker="o", s=13, c="#2171b5", edgecolors="white", linewidths=0.4, zorder=4)
    if phase is None:
        ax.scatter(x[relative_merge], y[relative_merge], marker="*", s=45, c="#fdae61", edgecolors="#a63603", linewidths=0.35, zorder=5)
    if auto_index is not None:
        ax.scatter(x[auto_index], y[auto_index], marker="D", s=26, c="#9e2f9e", edgecolors="white", linewidths=0.4, zorder=6)
    if phase_entry is not None:
        ax.scatter(x[phase_entry], y[phase_entry], marker="D", s=27, c="#9e2f9e", edgecolors="white", linewidths=0.4, zorder=7)
    if phase_cross is not None and not terminal_connector and not censored_entry:
        ax.scatter(x[phase_cross], y[phase_cross], marker="o", s=22, c="#2ca25f", edgecolors="white", linewidths=0.4, zorder=7)
    if phase_cross is not None and censored_entry:
        ax.scatter(x[phase_cross], y[phase_cross], marker="o", s=30, facecolors="none", edgecolors="#2ca25f", linewidths=1.0, zorder=8)
    if phase and phase.get("lane_drop_xy"):
        drop_x, drop_y = phase["lane_drop_xy"]
        ax.scatter(drop_x, drop_y, marker="^", s=30, c="#f1c40f", edgecolors="#7f6000", linewidths=0.4, zorder=7)
    if phase_cross is not None and terminal_connector:
        ax.scatter(x[phase_cross], y[phase_cross], marker="X", s=42, c="#2ca25f", edgecolors="white", linewidths=0.5, zorder=9)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    extra = ""
    if phase:
        cache_title = ""
    elif auto:
        actual = auto.get("first_outer_mainroad_frame")
        delta = int(actual) - merge_frame if actual is not None else None
        extra = f" | {auto['auto_label']} Δ={delta / 25:+.1f}s" if delta is not None else f" | {auto['auto_label']}"
    if phase:
        ax.set_title(f"r{item['recording_id']:02d} t{item['track_id']} | {item['start_lane_id']}", fontsize=6.2, pad=2)
    else:
        ax.set_title(
            f"r{item['recording_id']:02d} t{item['track_id']} | {item['start_lane_id']}\n"
            f"cache={merge_frame}{extra}", fontsize=6.2, pad=2
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制人工核验的轨迹接触表")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--auto-labels", type=Path, default=None)
    parser.add_argument("--phase-labels", type=Path, default=None)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--language", choices=sorted(FIGURE_TEXT), default="en")
    args = parser.parse_args()
    text = FIGURE_TEXT[args.language]
    if args.language == "zh":
        matplotlib.rcParams["font.sans-serif"] = [
            "PingFang SC", "Heiti SC", "Arial Unicode MS", "Droid Sans Fallback", "DejaVu Sans"
        ]
        matplotlib.rcParams["axes.unicode_minus"] = False
    sample_payload = json.loads(args.samples.read_text(encoding="utf-8"))
    requested_ids = {item["sample_id"] for item in sample_payload["samples"]}
    index = json.loads((args.data_root / "extraction_index.json").read_text(encoding="utf-8"))
    items = [item for item in index["samples"] if item["sample_id"] in requested_ids]
    missing = requested_ids - {item["sample_id"] for item in items}
    if missing:
        raise RuntimeError(f"samples absent from extraction index: {len(missing)}")
    auto_by_id = {}
    if args.auto_labels:
        auto_by_id = {item["sample_id"]: item for item in json.loads(args.auto_labels.read_text(encoding="utf-8"))["samples"]}
    phase_by_id = {}
    if args.phase_labels:
        phase_by_id = {item["sample_id"]: item for item in json.loads(args.phase_labels.read_text(encoding="utf-8"))["samples"]}
    by_loc: dict[int, list[dict]] = {}
    for item in items:
        by_loc.setdefault(int(item["location_id"]), []).append(item)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for loc, records in sorted(by_loc.items()):
        lines = map_lines(args.map_dir / f"exid_loc{loc}_orig.net.xml")
        page_size = args.cols * 3
        for page, start in enumerate(range(0, len(records), page_size), 1):
            current = records[start:start + page_size]
            rows = ceil(len(current) / args.cols)
            fig, axes = plt.subplots(rows, args.cols, figsize=(3.2 * args.cols, 3.25 * rows), dpi=180, squeeze=False)
            for ax, item in zip(axes.flat, current):
                draw_sample(ax, item, args.data_root, lines, auto_by_id.get(item["sample_id"]), phase_by_id.get(item["sample_id"]))
            for ax in axes.flat[len(current):]:
                ax.axis("off")
            fig.suptitle(text["title"].format(loc=loc, n=len(records)), fontsize=10)
            handles = [
                Line2D([0], [0], color="#2171b5", lw=2, label=text["approach"]),
                Line2D([0], [0], color="#f6bd60", lw=5, alpha=0.55, label=text["corridor"]),
                Line2D([0], [0], color="#f28e2b", lw=2, label=text["manoeuvre"]),
                Line2D([0], [0], color="#2ca25f", lw=2, label=text["mainline"]),
                Line2D([0], [0], marker="D", color="w", markerfacecolor="#9e2f9e", markeredgecolor="white", label=text["entry"]),
                Line2D([0], [0], marker="^", color="w", markerfacecolor="#f1c40f", markeredgecolor="#7f6000", label=text["drop"]),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca25f", markeredgecolor="white", label=text["end"]),
            ]
            if any(phase_by_id.get(item["sample_id"], {}).get("completion_type") == "terminal_connector" for item in current):
                handles.append(Line2D([0], [0], marker="X", color="w", markerfacecolor="#2ca25f", markeredgecolor="white", label=text["terminal"]))
            if any(phase_by_id.get(item["sample_id"], {}).get("completion_type") == "mainline_entry_censored" for item in current):
                handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#2ca25f", label=text["censored"]))
            if not phase_by_id:
                handles.append(Line2D([0], [0], marker="*", color="w", markerfacecolor="#fdae61", markeredgecolor="#a63603", label="legacy cache"))
            fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.4, framealpha=0.95)
            fig.tight_layout(rect=(0, 0.08, 1, 0.95))
            fig.savefig(args.output_dir / f"loc{loc}_review_contact_sheet_{page:02d}.png", bbox_inches="tight")
            plt.close(fig)
    (args.output_dir / "README.txt").write_text(
        text["readme"],
        encoding="utf-8",
    )
    print(f"rendered={len(items)} samples into {args.output_dir}")


if __name__ == "__main__":
    main()
