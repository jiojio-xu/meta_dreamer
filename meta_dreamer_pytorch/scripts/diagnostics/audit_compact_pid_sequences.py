#!/usr/bin/env python3
"""Audit compact closed-loop RGB/action sequence caches before training.

The cache is intentionally reward-unlabelled.  This validator makes that
contract explicit and catches corrupt, black, desynchronised, or incomplete
sequences before a world model is pointed at the files.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


REQUIRED = {
    "bev_images", "actions", "rewards", "dones", "frame", "location_id",
    "recording_id", "track_id", "sequence_stride_steps", "reward_status",
}


def scalar(value) -> object:
    return value.item() if getattr(value, "ndim", 1) == 0 else value


def audit(path: Path, expected_size: int | None, expected_stride: int | None) -> dict:
    with np.load(path, allow_pickle=False) as data:
        missing = sorted(REQUIRED - set(data.files))
        if missing:
            return {"file": path.name, "valid": False, "issues": [f"missing={missing}"]}
        images, actions, rewards = data["bev_images"], data["actions"], data["rewards"]
        dones, frames = data["dones"], data["frame"]
        stride = int(scalar(data["sequence_stride_steps"]))
        reward_status = str(scalar(data["reward_status"]))
        issues: list[str] = []
        if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
            issues.append(f"invalid_image_layout={images.shape},{images.dtype}")
        if expected_size is not None and images.shape[1:3] != (expected_size, expected_size):
            issues.append(f"unexpected_image_size={images.shape[1:3]}")
        n = len(images)
        if not (len(actions) == len(rewards) == len(dones) == len(frames) == n):
            issues.append("length_mismatch")
        if actions.ndim != 2 or actions.shape[-1] != 2 or not np.isfinite(actions).all():
            issues.append("invalid_actions")
        elif float(np.abs(actions).max()) > 1.001:
            issues.append("action_out_of_range")
        if n and not np.all(np.diff(frames) == stride):
            issues.append("raw_frame_stride_mismatch")
        if expected_stride is not None and stride != expected_stride:
            issues.append(f"unexpected_stride={stride}")
        if int(dones.astype(bool).sum()) > 1 or (dones.any() and not bool(dones[-1])):
            issues.append("invalid_done_layout")
        if reward_status != "unlabeled_do_not_train_reward_head":
            issues.append(f"unexpected_reward_status={reward_status}")
        if not np.allclose(rewards, 0.0):
            issues.append("unlabelled_reward_not_zero")
        image_mean = float(images.mean()) if n else 0.0
        image_std = float(images.std()) if n else 0.0
        if image_mean <= 2.0 or image_std <= 1.0:
            issues.append("blank_or_near_constant_images")
        return {
            "file": path.name,
            "valid": not issues,
            "issues": issues,
            "location_id": int(scalar(data["location_id"])),
            "recording_id": int(scalar(data["recording_id"])),
            "track_id": int(scalar(data["track_id"])),
            "frames": n,
            "frame_first": int(frames[0]) if n else None,
            "frame_last": int(frames[-1]) if n else None,
            "stride_steps": stride,
            "image_mean": image_mean,
            "image_std": image_std,
            "action_abs_max": float(np.abs(actions).max()) if len(actions) else 0.0,
            "byte_size": path.stat().st_size,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit compact closed-loop PID sequence NPZ files")
    parser.add_argument("--sequence-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--expected-per-location", type=int, default=15)
    args = parser.parse_args()

    files = sorted(args.sequence_dir.glob("*_closed_loop_sequence.npz"))
    if not files:
        raise FileNotFoundError(f"No compact sequences in {args.sequence_dir}")
    records = [audit(path, args.image_size, args.stride) for path in files]
    valid = [row for row in records if row["valid"]]
    loc_counts = Counter(row.get("location_id") for row in valid)
    expected = {loc: args.expected_per_location for loc in range(7)}
    missing_locs = {loc: expected[loc] - loc_counts.get(loc, 0) for loc in expected if loc_counts.get(loc, 0) != expected[loc]}
    payload = {
        "schema_version": 1,
        "kind": "compact_closed_loop_pid_sequence_audit",
        "contract": {
            "image_size_px": args.image_size,
            "stride_steps": args.stride,
            "reward_status": "unlabeled_do_not_train_reward_head",
            "alignment": "one RGB image, applied action, and raw exiD frame per exported item",
        },
        "summary": {
            "files": len(records), "valid": len(valid), "invalid": len(records) - len(valid),
            "total_frames": int(sum(row.get("frames", 0) for row in valid)),
            "frame_count_min": min(row["frames"] for row in valid) if valid else None,
            "frame_count_median": float(np.median([row["frames"] for row in valid])) if valid else None,
            "frame_count_max": max(row["frames"] for row in valid) if valid else None,
            "total_bytes": int(sum(row.get("byte_size", 0) for row in valid)),
            "per_location_valid": {str(loc): loc_counts.get(loc, 0) for loc in range(7)},
            "coverage_mismatch": {str(loc): count for loc, count in missing_locs.items()},
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))
    if len(valid) != len(records) or missing_locs:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
