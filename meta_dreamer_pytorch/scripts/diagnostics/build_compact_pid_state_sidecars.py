#!/usr/bin/env python3
"""Align compact PID image sequences with phase, PID-state, and TTC sidecars.

The resulting files do not duplicate RGB frames.  They are lightweight state
targets indexed by the exact raw exiD frames retained in each compact sequence.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


NEIGHBOUR_FIELDS = (
    "ego_state", "current_front", "target_main_front", "target_main_rear",
    "current_front_track_id", "target_main_front_track_id", "target_main_rear_track_id",
    "current_front_lateral_m", "target_main_front_lateral_m", "target_main_rear_lateral_m",
    "current_front_lateral_conflict", "target_main_front_lateral_conflict",
    "target_main_rear_lateral_conflict", "local_same_direction_count", "min_ttc", "min_ttc_valid",
    "offline_progress_delta",
)
PID_FIELDS = (
    "position_error_m", "position_m", "reference_position_m", "speed_mps",
    "reference_speed_mps", "pid_target_speed_mps", "progress_error_m", "on_lane",
    "collision", "out_of_road", "environment_reward", "action",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def aligned_indices(source_frames: np.ndarray, wanted_frames: np.ndarray, source_name: str) -> np.ndarray:
    lookup = {int(frame): index for index, frame in enumerate(source_frames)}
    missing = [int(frame) for frame in wanted_frames if int(frame) not in lookup]
    if missing:
        raise ValueError(f"{source_name} misses {len(missing)} requested frames, first={missing[0]}")
    return np.asarray([lookup[int(frame)] for frame in wanted_frames], dtype=np.int64)


def phase_labels(frames: np.ndarray, item: dict) -> np.ndarray:
    entry = item.get("merge_zone_entry_frame")
    cross = item.get("mainline_cross_frame")
    stable = item.get("mainline_stable_frame")
    if entry is None or cross is None or stable is None:
        raise ValueError(f"Verified compact sample lacks phase anchors: {item['sample_id']}")
    phase = np.zeros(len(frames), dtype=np.int8)
    phase[frames >= int(entry)] = 1
    phase[frames >= int(cross)] = 2
    return phase


def main() -> None:
    parser = argparse.ArgumentParser(description="Build aligned compact PID state sidecars")
    parser.add_argument("--batch-summary", type=Path, required=True)
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--key-neighbour-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--index-output", type=Path, required=True)
    args = parser.parse_args()

    batch = read_json(args.batch_summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for row in batch["rows"]:
        if row["status"] not in {"completed", "resumed"}:
            continue
        item, summary = row["item"], row["summary"]
        if summary["collision"] or summary["out_of_road"] or not summary["reached_reference_stable_entry"]:
            continue
        sample_id = item["sample_id"]
        seq_path = args.sequence_dir / f"{sample_id}_closed_loop_sequence.npz"
        pid_path = args.rollout_dir / f"{sample_id}_pid_rollout.npz"
        neighbour_path = args.key_neighbour_root / item["split"] / f"loc{item['location_id']}" / f"rec{int(item['recording_id']):02d}" / f"track{item['track_id']}.npz"
        if not seq_path.is_file() or not pid_path.is_file() or not neighbour_path.is_file():
            missing = [str(path) for path in (seq_path, pid_path, neighbour_path) if not path.is_file()]
            raise FileNotFoundError("Missing source sidecar: " + ", ".join(missing))
        with np.load(seq_path, allow_pickle=False) as sequence, np.load(pid_path, allow_pickle=False) as pid, np.load(neighbour_path, allow_pickle=False) as neighbour:
            frames = sequence["frame"].astype(np.int32)
            pid_idx = aligned_indices(pid["raw_frame"], frames, f"PID rollout {sample_id}")
            neighbour_idx = aligned_indices(neighbour["frame"], frames, f"neighbour sidecar {sample_id}")
            payload = {
                "frame": frames,
                "phase": phase_labels(frames, item),
                "merge_zone_entry_frame": np.asarray(int(item["merge_zone_entry_frame"]), dtype=np.int32),
                "mainline_cross_frame": np.asarray(int(item["mainline_cross_frame"]), dtype=np.int32),
                "mainline_stable_frame": np.asarray(int(item["mainline_stable_frame"]), dtype=np.int32),
                "location_id": np.asarray(int(item["location_id"]), dtype=np.int32),
                "recording_id": np.asarray(int(item["recording_id"]), dtype=np.int32),
                "track_id": np.asarray(int(item["track_id"]), dtype=np.int32),
            }
            for field in PID_FIELDS:
                if field not in pid:
                    raise KeyError(f"PID rollout {sample_id} lacks {field}")
                payload[f"pid_{field}"] = pid[field][pid_idx]
            for field in NEIGHBOUR_FIELDS:
                if field not in neighbour:
                    raise KeyError(f"Neighbour sidecar {sample_id} lacks {field}")
                payload[field] = neighbour[field][neighbour_idx]
        output = args.output_dir / f"{sample_id}_state.npz"
        np.savez_compressed(output, **payload)
        records.append({
            "sample_id": sample_id, "split": item["split"], "location_id": int(item["location_id"]),
            "frames": len(frames), "state_file": output.name,
        })
    counts = Counter(record["split"] for record in records)
    payload = {
        "schema_version": 1,
        "kind": "compact_pid_image_state_alignment",
        "alignment": "exact raw exiD frame match across RGB sequence, closed-loop PID rollout, and key-neighbour sidecar",
        "reward_contract": "environment_reward retained for audit only; final reward sidecar still pending",
        "summary": {"samples": len(records), "frames": int(sum(row["frames"] for row in records)), "split_counts": dict(sorted(counts.items()))},
        "records": records,
    }
    args.index_output.parent.mkdir(parents=True, exist_ok=True)
    args.index_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
