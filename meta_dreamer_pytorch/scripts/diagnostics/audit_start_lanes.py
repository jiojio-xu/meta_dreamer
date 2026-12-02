"""Map every legacy merge candidate to its actual SUMO start lane.

This uses the first raw exiD position for each track in the existing merge
cache.  It deliberately does not infer which lanes are ramps: that final,
small mapping is supplied by the researcher after inspecting the numbered
start-lane table/map.
"""
from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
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
            points = np.asarray([[float(value) for value in item.split(",")[:2]] for item in raw], dtype=np.float64)
            starts.extend(points[:-1])
            ends.extend(points[1:])
            lane_ids.extend([lane.get("id", "")] * (len(points) - 1))
            edge_ids.extend([edge.get("id", "")] * (len(points) - 1))
    return np.asarray(starts), np.asarray(ends), lane_ids, edge_ids


def nearest_lane(point: np.ndarray, starts: np.ndarray, ends: np.ndarray, lane_ids: list[str], edge_ids: list[str]) -> tuple[str, str, float]:
    vector = ends - starts
    fraction = np.clip(np.sum((point - starts) * vector, axis=1) / np.sum(vector * vector, axis=1), 0.0, 1.0)
    distance2 = np.sum((point - (starts + fraction[:, None] * vector)) ** 2, axis=1)
    index = int(np.argmin(distance2))
    return edge_ids[index], lane_ids[index], float(np.sqrt(distance2[index]))


def main() -> None:
    parser = argparse.ArgumentParser(description="输出旧 merge 候选的起始 SUMO 车道编号")
    parser.add_argument("--merge-cache", type=Path, required=True)
    parser.add_argument("--raw-csv-dir", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cache = json.loads(args.merge_cache.read_text(encoding="utf-8"))
    report = {"schema_version": 1, "definition": "nearest normal SUMO lane to first raw exiD track position", "locations": []}
    for loc_text, entries in sorted(cache.items(), key=lambda item: int(item[0])):
        loc = int(loc_text)
        starts, ends, lane_ids, edge_ids = lane_segments(args.map_dir / f"exid_loc{loc}_orig.net.xml")
        wanted: dict[int, set[int]] = defaultdict(set)
        for entry in entries:
            wanted[int(entry["rid"])].add(int(entry["tid"]))
        counts: Counter[tuple[str, str]] = Counter()
        examples: dict[tuple[str, str], list[dict]] = defaultdict(list)
        missing: list[dict] = []
        for recording_id, track_ids in sorted(wanted.items()):
            csv_path = args.raw_csv_dir / f"{recording_id:02d}_tracks.csv"
            first: dict[int, tuple[int, float, float]] = {}
            with csv_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    track_id = int(row["trackId"])
                    if track_id not in track_ids:
                        continue
                    frame = int(row["frame"])
                    if track_id not in first or frame < first[track_id][0]:
                        first[track_id] = (frame, float(row["xCenter"]), float(row["yCenter"]))
            found = set(first)
            missing.extend({"recording_id": recording_id, "track_id": track_id} for track_id in sorted(track_ids - found))
            for track_id, (frame, x_center, y_center) in first.items():
                edge_id, lane_id, distance = nearest_lane(np.asarray([x_center, y_center]), starts, ends, lane_ids, edge_ids)
                key = (edge_id, lane_id)
                counts[key] += 1
                if len(examples[key]) < 5:
                    examples[key].append({"recording_id": recording_id, "track_id": track_id, "frame": frame,
                                          "start_xy": [round(x_center, 3), round(y_center, 3)],
                                          "distance_to_lane_m": round(distance, 3)})
        lanes = [
            {"edge_id": edge, "lane_id": lane, "track_count": count, "examples": examples[(edge, lane)]}
            for (edge, lane), count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ]
        report["locations"].append({"location_id": loc, "candidate_tracks": len(entries), "matched_tracks": sum(counts.values()),
                                    "missing_raw_tracks": missing, "start_lanes": lanes})
        print(f"loc{loc}: candidates={len(entries)} start_lanes={len(lanes)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
