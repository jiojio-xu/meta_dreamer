"""Conservative first-pass labels for the small human-review set.

The script labels only the map-defined ramp-to-first-main-road transition.
It intentionally does not equate later inward mainline lane changes with the
merge event, and keeps weak map matches in a review bucket.
"""
from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np


def lane_segments(net_path: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    root = ET.parse(net_path).getroot()
    starts, ends, lane_ids, edge_ids = [], [], [], []
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        for lane in edge.findall("lane"):
            raw = lane.get("shape", "").split()
            if len(raw) < 2:
                continue
            points = np.asarray([[float(v) for v in token.split(",")[:2]] for token in raw], dtype=np.float64)
            starts.extend(points[:-1]); ends.extend(points[1:])
            lane_ids.extend([lane.get("id", "")] * (len(points) - 1))
            edge_ids.extend([edge.get("id", "")] * (len(points) - 1))
    return np.asarray(starts), np.asarray(ends), lane_ids, edge_ids


def match_track(points: np.ndarray, starts: np.ndarray, ends: np.ndarray, lanes: list[str], edges: list[str]):
    vector = ends - starts
    denom = np.sum(vector * vector, axis=1)
    matched_edges, matched_lanes, distances = [], [], []
    for point in points:
        fraction = np.clip(np.sum((point - starts) * vector, axis=1) / denom, 0.0, 1.0)
        distance2 = np.sum((point - (starts + fraction[:, None] * vector)) ** 2, axis=1)
        index = int(np.argmin(distance2))
        matched_edges.append(edges[index]); matched_lanes.append(lanes[index]); distances.append(float(np.sqrt(distance2[index])))
    return matched_edges, matched_lanes, np.asarray(distances)


def main() -> None:
    parser = argparse.ArgumentParser(description="为人工核验样本生成保守的主路进入初标")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--endpoint-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stable-frames", type=int, default=25, help="25 Hz 下持续主路至少 1 秒")
    parser.add_argument("--max-distance-m", type=float, default=2.5)
    args = parser.parse_args()
    index = json.loads((args.data_root / "extraction_index.json").read_text(encoding="utf-8"))["samples"]
    config = json.loads(args.endpoint_config.read_text(encoding="utf-8"))
    segment_cache = {}
    output = []
    for item in index:
        loc = int(item["location_id"])
        if loc not in segment_cache:
            segment_cache[loc] = lane_segments(args.map_dir / f"exid_loc{loc}_orig.net.xml")
        start_edge = item["start_edge_id"]
        groups = [group for group in config[str(loc)]["ramp_groups"] if start_edge in group["edges"]]
        target_edges = sorted({edge for group in groups for edge in group["main_roads"]})
        ramp_edges = {edge for group in groups for edge in group["edges"]}
        with np.load(args.data_root / item["data_path"], allow_pickle=False) as data:
            frames = data["frame"].astype(int)
            points = np.column_stack((data["xCenter"], data["yCenter"]))
            cache_relative = int(data["merge_idx_cache_relative"])
        edges, lanes, distances = match_track(points, *segment_cache[loc])
        hits = [i for i, (edge, dist) in enumerate(zip(edges, distances)) if edge in target_edges and dist <= args.max_distance_m]
        label = "not_merged"
        entry = stable = None
        confidence = "high"
        if hits:
            entry = hits[0]
            # Once it has entered the configured outer main edge, require one
            # second of consecutive non-ramp, map-close points before calling it stable.
            for candidate in hits:
                stop = min(len(edges), candidate + args.stable_frames)
                if stop - candidate < args.stable_frames:
                    continue
                valid = [distances[j] <= args.max_distance_m and edges[j] not in ramp_edges for j in range(candidate, stop)]
                if all(valid):
                    stable = candidate
                    label = "true_ramp_to_main_merge"
                    break
            if stable is None:
                label, confidence = "review_target_reached_not_stable", "medium"
        median_distance = float(np.median(distances))
        if median_distance > args.max_distance_m:
            label, confidence = "review_low_map_match", "low"
        entry_lane = lanes[entry] if entry is not None else ""
        post_transition = None
        if stable is not None:
            # This only records a later lane-ID change for review; it does not
            # alter the primary merge label.
            for j in range(stable + args.stable_frames, len(lanes)):
                if lanes[j] != entry_lane and distances[j] <= args.max_distance_m and edges[j] not in ramp_edges:
                    post_transition = j
                    break
        output.append({
            **item,
            "auto_label": label,
            "auto_confidence": confidence,
            "target_main_edges": target_edges,
            "map_match_median_m": round(median_distance, 3),
            "cached_merge_frame": int(frames[cache_relative]),
            "first_outer_mainroad_frame": int(frames[entry]) if entry is not None else None,
            "stable_mainroad_frame": int(frames[stable]) if stable is not None else None,
            "entry_lane_id": entry_lane or None,
            "post_merge_lane_transition_frame": int(frames[post_transition]) if post_transition is not None else None,
            "post_merge_lane_transition_lane": lanes[post_transition] if post_transition is not None else None,
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": 1, "definition": "first configured main-road edge plus 1s non-ramp persistence", "samples": output}
    (args.output_dir / "auto_labels.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = ["sample_id", "location_id", "recording_id", "track_id", "start_lane_id", "auto_label", "auto_confidence", "cached_merge_frame", "first_outer_mainroad_frame", "stable_mainroad_frame", "entry_lane_id", "post_merge_lane_transition_frame", "post_merge_lane_transition_lane", "map_match_median_m"]
    with (args.output_dir / "auto_labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows([{key: item.get(key, "") for key in columns} for item in output])
    review_columns = [
        "sample_id", "location_id", "recording_id", "track_id", "start_lane_id", "merge_idx_cache",
        "selection_status", "review_status", "is_true_ramp_to_main_merge", "merge_start_frame",
        "first_outer_mainroad_frame", "stable_mainroad_frame", "post_merge_inner_lane_change",
        "inner_lane_change_frame", "episode_end_frame", "reject_reason", "notes"
    ]
    with (args.output_dir / "proposed_review_labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=review_columns); writer.writeheader()
        for item in output:
            is_true = item["auto_label"] == "true_ramp_to_main_merge"
            writer.writerow({
                "sample_id": item["sample_id"], "location_id": item["location_id"],
                "recording_id": item["recording_id"], "track_id": item["track_id"],
                "start_lane_id": item["start_lane_id"], "merge_idx_cache": item["merge_idx_cache"],
                "selection_status": item["selection_status"],
                "review_status": "auto_labeled_needs_visual_confirmation",
                "is_true_ramp_to_main_merge": str(is_true).lower(),
                # The map transition itself is the reliable automatic event;
                # onset and post-merge inward lane changes require visual review.
                "merge_start_frame": "", "first_outer_mainroad_frame": item["first_outer_mainroad_frame"],
                "stable_mainroad_frame": item["stable_mainroad_frame"],
                "post_merge_inner_lane_change": "", "inner_lane_change_frame": "",
                "episode_end_frame": "", "reject_reason": "",
                "notes": f"auto={item['auto_label']}; cache_delta_s={(item['first_outer_mainroad_frame'] - item['cached_merge_frame']) / 25:.2f}" if item["first_outer_mainroad_frame"] is not None else f"auto={item['auto_label']}",
            })
    counts: dict[str, int] = defaultdict(int)
    for item in output: counts[item["auto_label"]] += 1
    print(json.dumps(dict(sorted(counts.items())), ensure_ascii=False))


if __name__ == "__main__":
    main()
