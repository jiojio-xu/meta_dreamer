#!/usr/bin/env python3
"""Select decorrelated, density-stratified train seeds for counterfactual work.

This selector deliberately has no collision label or action perturbation.  It
only produces a CPU-cheap candidate pool; key-neighbour/TTC features are
computed afterwards for the selected raw exiD trajectories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def rank_key(seed: int, density_bin: str, row: dict) -> str:
    value = f"{seed}:{density_bin}:{row['sample_id']}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def label_terciles(rows: list[dict]) -> None:
    ranked = sorted(rows, key=lambda row: (row["local_same_direction_density_mean"], row["sample_id"]))
    for index, row in enumerate(ranked):
        n = len(ranked)
        row["density_bin_within_location"] = "Low" if index < n // 3 else "Mid" if index < 2 * n // 3 else "High"


def anchor(row: dict) -> int:
    value = row.get("mainline_cross_frame") or row.get("merge_zone_entry_frame")
    if value is None:
        raise ValueError(f"{row['sample_id']} has no merge anchor")
    return int(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build recording-aware train counterfactual seed pool")
    parser.add_argument("--experiment-manifest", type=Path, required=True)
    parser.add_argument("--density-profiles", type=Path, required=True)
    parser.add_argument("--per-location", type=int, default=15)
    parser.add_argument("--max-per-recording", type=int, default=3)
    parser.add_argument("--min-anchor-separation-frames", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--exclude-selection", type=Path, action="append", default=[],
                        help="Exclude sample IDs from a previous selection; repeat to exclude multiple batches")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_location < 3 or args.per_location % 3:
        raise ValueError("--per-location must be a positive multiple of three")
    if args.max_per_recording < 1 or args.min_anchor_separation_frames < 0:
        raise ValueError("recording and anchor constraints must be non-negative")

    manifest = json.loads(args.experiment_manifest.read_text(encoding="utf-8"))
    profiles = {row["sample_id"]: row for row in json.loads(args.density_profiles.read_text(encoding="utf-8"))["profiles"]}
    excluded = set()
    for path in args.exclude_selection:
        previous = json.loads(path.read_text(encoding="utf-8"))
        excluded.update(row["sample_id"] for row in previous["selections"]["train"])
    candidates_by_loc: dict[int, list[dict]] = defaultdict(list)
    for item in manifest["splits"]["train"]["verified_completion"]:
        if item["sample_id"] in excluded:
            continue
        profile = profiles.get(item["sample_id"])
        if profile is None:
            raise KeyError(f"density profile missing: {item['sample_id']}")
        candidates_by_loc[int(item["location_id"])].append({
            **item, **profile, "split": "train", "seed_anchor_frame": anchor(item),
        })

    selected: list[dict] = []
    per_bin = args.per_location // 3
    for location_id, rows in sorted(candidates_by_loc.items()):
        label_terciles(rows)
        selected_in_recording: dict[int, list[int]] = defaultdict(list)
        for density_bin in ("Low", "Mid", "High"):
            eligible = [row for row in rows if row["density_bin_within_location"] == density_bin]
            chosen: list[dict] = []
            for row in sorted(eligible, key=lambda value: rank_key(args.seed, density_bin, value)):
                recording = int(row["recording_id"])
                anchors = selected_in_recording[recording]
                if len(anchors) >= args.max_per_recording:
                    continue
                if any(abs(row["seed_anchor_frame"] - existing) < args.min_anchor_separation_frames for existing in anchors):
                    continue
                chosen.append({**row, "counterfactual_seed_stratum": density_bin})
                anchors.append(row["seed_anchor_frame"])
                if len(chosen) == per_bin:
                    break
            if len(chosen) != per_bin:
                raise RuntimeError(
                    f"loc{location_id} {density_bin}: selected {len(chosen)}/{per_bin}; "
                    "relax no constraints silently"
                )
            selected.extend(chosen)

    summary = {
        "samples": len(selected),
        "by_location": dict(sorted(Counter(row["location_id"] for row in selected).items())),
        "by_density_bin": dict(sorted(Counter(row["counterfactual_seed_stratum"] for row in selected).items())),
        "unique_location_recordings": len({(row["location_id"], row["recording_id"]) for row in selected}),
        "max_samples_per_location_recording": max(Counter((row["location_id"], row["recording_id"]) for row in selected).values()),
    }
    payload = {
        "schema_version": 1,
        "purpose": "train-only decorrelated candidate seeds for later key-neighbour/TTC audit and bounded counterfactual rollouts",
        "source_experiment_manifest": str(args.experiment_manifest),
        "source_density_profiles": str(args.density_profiles),
        "constraints": {
            "split": "train verified_completion only; loc1/loc3 excluded",
            "per_location": args.per_location,
            "within_location_density_terciles": "equal Low/Mid/High count",
            "max_per_location_recording": args.max_per_recording,
            "min_mainline_cross_anchor_separation_frames": args.min_anchor_separation_frames,
            "ranking": "SHA-256(seed, density_bin, sample_id)",
            "seed": args.seed,
            "excluded_sample_count": len(excluded),
            "excluded_selections": [str(path) for path in args.exclude_selection],
        },
        "summary": summary,
        # Key-neighbour builder consumes this existing selection schema.
        "selections": {"train": selected},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
