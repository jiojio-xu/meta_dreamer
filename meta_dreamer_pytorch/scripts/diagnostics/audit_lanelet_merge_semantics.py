#!/usr/bin/env python3
"""Validate legacy merge indices against Lanelet2 on-ramp -> main-road semantics.

This is a map-grounded audit, not an online success label.  A pass establishes
that the cached merge frame is a stable lanelet transition; MetaDrive replay is
still required for collision, out-of-road and true_merge_success.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

PYTORCH_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PYTORCH_ROOT))
from experiment_pipeline.manifest import find_tracks, write_json_atomic


def scalar(data: np.lib.npyio.NpzFile, key: str) -> int:
    value = data[key]
    return int(value.item() if value.ndim == 0 else value)


def lanelet_classes(osm_path: Path) -> tuple[set[int], set[int]]:
    root = ET.parse(osm_path).getroot()
    onramp, main = set(), set()
    for relation in root.findall("relation"):
        tags = {item.get("k"): item.get("v") for item in relation.findall("tag")}
        if tags.get("type") != "lanelet":
            continue
        lanelet_id = int(relation.get("id"))
        if tags.get("onramp") == "yes":
            onramp.add(lanelet_id)
        elif tags.get("subtype") == "highway":
            main.add(lanelet_id)
    return onramp, main


def run_before(values: np.ndarray, index: int, accepted: set[int]) -> int:
    count = 0
    for value in values[index - 1::-1]:
        if int(value) not in accepted:
            break
        count += 1
    return count


def run_after(values: np.ndarray, index: int, accepted: set[int]) -> int:
    count = 0
    for value in values[index:]:
        if int(value) not in accepted:
            break
        count += 1
    return count


def audit_track(path: Path, root: Path, classes: dict[int, tuple[set[int], set[int]]], stable_frames: int) -> dict:
    with np.load(path, allow_pickle=False) as data:
        loc, rid, tid = (scalar(data, key) for key in ("location_id", "recording_id", "track_id"))
        lanelets = np.asarray(data["lanelet_ids"], dtype=np.int64)
        merge_idx = scalar(data, "merge_frame_idx")
    onramp, main = classes[loc]
    record = {
        "source_npz": path.relative_to(root).as_posix(), "location_id": loc,
        "recording_id": rid, "track_id": tid, "legacy_merge_idx": merge_idx,
        "status": "review", "label_interpretation": "lanelet_transition_candidate_not_true_merge_success",
    }
    if not 0 < merge_idx < len(lanelets):
        record["reason"] = "merge index outside transition range"
        return record
    before, after = int(lanelets[merge_idx - 1]), int(lanelets[merge_idx])
    pre_count = run_before(lanelets, merge_idx, onramp)
    post_count = run_after(lanelets, merge_idx, main)
    record.update({
        "lanelet_before": before, "lanelet_after": after,
        "before_is_onramp": before in onramp, "after_is_main_road": after in main,
        "contiguous_onramp_frames_before": pre_count,
        "contiguous_main_road_frames_after": post_count,
    })
    if before in onramp and after in main and pre_count >= stable_frames and post_count >= stable_frames:
        record["status"] = "pass"
        record["reason"] = "stable onramp-to-main lanelet transition"
    elif before in onramp and after in main:
        record["reason"] = "transition exists but pre/post stable duration is short"
    else:
        record["reason"] = "legacy merge index is not an onramp-to-main lanelet transition"
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="审计 legacy merge_idx 的 Lanelet2 语义")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--lanelet-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stable-frames", type=int, default=20)
    args = parser.parse_args()

    tracks = find_tracks(args.data_dir)
    locations = sorted({scalar(np.load(path, allow_pickle=False), "location_id") for path in tracks})
    classes = {loc: lanelet_classes(args.lanelet_dir / f"location{loc}.osm") for loc in locations}
    records = [audit_track(path, args.data_dir, classes, args.stable_frames) for path in tracks]
    counts = Counter(record["status"] for record in records)
    payload = {
        "schema_version": 1,
        "label_definition": "legacy merge_idx validated as onramp->main lanelet transition",
        "not_a_label": "true_merge_success; requires replay safety and target-lane persistence",
        "stable_frames": args.stable_frames,
        "summary": {"total": len(records), **dict(sorted(counts.items()))},
        "tracks": records,
    }
    write_json_atomic(payload, args.output)
    print(f"summary={payload['summary']} output={args.output}")


if __name__ == "__main__":
    main()
