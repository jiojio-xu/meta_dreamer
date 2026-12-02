"""Build a reproducible merge manifest from manually confirmed start lanes.

In addition to start-lane membership, the track must visit the configured
downstream main-road edge around its legacy merge index.  This rejects vehicles
that remain on a ramp continuation despite starting in a valid ramp lane.
"""
from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_start_lanes import lane_segments, nearest_lane


def raw_tracks(csv_path: Path, track_ids: set[int]) -> dict[int, np.ndarray]:
    values: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            track_id = int(row["trackId"])
            if track_id in track_ids:
                values[track_id].append((int(row["frame"]), float(row["xCenter"]), float(row["yCenter"])))
    return {
        track_id: np.asarray([[x, y] for _, x, y in sorted(frames)], dtype=np.float64)
        for track_id, frames in values.items()
    }


def nearest_lanes_batch(
    points: np.ndarray, starts: np.ndarray, ends: np.ndarray, lane_ids: list[str], edge_ids: list[str]
) -> list[tuple[str, str, float]]:
    """Vectorised nearest-lane lookup for a short merge window."""
    vector = ends - starts
    denominator = np.sum(vector * vector, axis=1)
    relative = points[:, None, :] - starts[None, :, :]
    fraction = np.clip(np.sum(relative * vector[None, :, :], axis=2) / denominator[None, :], 0.0, 1.0)
    distance2 = np.sum((points[:, None, :] - (starts[None, :, :] + fraction[:, :, None] * vector[None, :, :])) ** 2, axis=2)
    indexes = np.argmin(distance2, axis=1)
    return [(edge_ids[int(index)], lane_ids[int(index)], float(np.sqrt(distance2[row, index]))) for row, index in enumerate(indexes)]


def main() -> None:
    parser = argparse.ArgumentParser(description="按人工确认的起始 lane 生成真实汇入 manifest")
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--merge-cache", type=Path, required=True)
    parser.add_argument("--raw-csv-dir", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-before", type=int, default=10)
    parser.add_argument("--window-after", type=int, default=100)
    parser.add_argument("--max-lane-distance-m", type=float, default=8.0)
    args = parser.parse_args()
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    cache = json.loads(args.merge_cache.read_text(encoding="utf-8"))
    endpoint_config = json.loads(args.endpoints.read_text(encoding="utf-8"))
    selected, rejected = [], []
    summary: dict[str, Counter] = defaultdict(Counter)
    for loc_text, entries in sorted(cache.items(), key=lambda item: int(item[0])):
        loc = int(loc_text)
        allowed = set(rules["allowed_start_lanes"].get(loc_text, []))
        starts, ends, lane_ids, edge_ids = lane_segments(args.map_dir / f"exid_loc{loc}_orig.net.xml")
        edge_to_main: dict[str, set[str]] = defaultdict(set)
        for group in endpoint_config[loc_text]["ramp_groups"]:
            for edge in group["edges"]:
                edge_to_main[edge].update(group.get("main_roads", []))
        by_recording: dict[int, list[dict]] = defaultdict(list)
        for entry in entries:
            by_recording[int(entry["rid"])].append(entry)
        for recording_id, recording_entries in sorted(by_recording.items()):
            tracks = raw_tracks(args.raw_csv_dir / f"{recording_id:02d}_tracks.csv", {int(e["tid"]) for e in recording_entries})
            for entry in recording_entries:
                track_id, merge_idx = int(entry["tid"]), int(entry["merge_idx"])
                positions = tracks.get(track_id)
                base = {"location_id": loc, "recording_id": recording_id, "track_id": track_id, "merge_idx": merge_idx}
                if positions is None or not len(positions):
                    rejected.append({**base, "reason": "missing_raw_track"})
                    summary[str(loc)]["missing_raw_track"] += 1
                    continue
                start_edge, start_lane, start_distance = nearest_lane(positions[0], starts, ends, lane_ids, edge_ids)
                base.update({"start_edge_id": start_edge, "start_lane_id": start_lane,
                             "start_lane_distance_m": round(start_distance, 4)})
                if start_lane not in allowed:
                    rejected.append({**base, "reason": "start_lane_not_user_allowed"})
                    summary[str(loc)]["start_lane_not_user_allowed"] += 1
                    continue
                target_edges = sorted(edge_to_main.get(start_edge, set()))
                if not target_edges:
                    rejected.append({**base, "reason": "allowed_start_edge_missing_target_main_road"})
                    summary[str(loc)]["allowed_start_edge_missing_target_main_road"] += 1
                    continue
                first = max(0, merge_idx - args.window_before)
                last = min(len(positions), merge_idx + args.window_after + 1)
                hits = []
                frame_indexes = list(range(first, last, 5))
                if frame_indexes[-1] != last - 1:
                    frame_indexes.append(last - 1)
                for frame_idx, (edge, lane, distance) in zip(
                    frame_indexes, nearest_lanes_batch(positions[frame_indexes], starts, ends, lane_ids, edge_ids)
                ):
                    if edge in target_edges and distance <= args.max_lane_distance_m:
                        hits.append({"frame_idx": frame_idx, "edge_id": edge, "lane_id": lane,
                                     "distance_m": round(distance, 4)})
                        break
                if not hits:
                    rejected.append({**base, "target_main_edges": target_edges,
                                     "reason": "never_reaches_target_main_road_near_merge"})
                    summary[str(loc)]["never_reaches_target_main_road_near_merge"] += 1
                    continue
                selected.append({**base, "target_main_edges": target_edges, "target_main_hit": hits[0],
                                 "status": "selected_user_start_lane_and_topology_verified"})
                summary[str(loc)]["selected"] += 1
    payload = {
        "schema_version": 1,
        "rules": str(args.rules),
        "source_merge_cache": str(args.merge_cache),
        "topology_check": {
            "description": "visit configured main-road edge in a window around merge_idx",
            "window_before_frames": args.window_before, "window_after_frames": args.window_after,
            "max_lane_distance_m": args.max_lane_distance_m,
        },
        "summary": {loc: dict(sorted(counts.items())) for loc, counts in sorted(summary.items(), key=lambda item: int(item[0]))},
        "selected": selected, "rejected": rejected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"selected={len(selected)} rejected={len(rejected)} summary={payload['summary']}")


if __name__ == "__main__":
    main()
