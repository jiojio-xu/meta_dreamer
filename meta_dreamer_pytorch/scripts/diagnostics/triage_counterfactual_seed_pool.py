#!/usr/bin/env python3
"""Triage a decorrelated seed pool using raw key-neighbour sidecars.

Only map-labelled merge frames are scored.  The output preserves the
``selections`` schema consumed by closed-loop diagnostics, while explicitly
recording that it contains *candidates*, not risk labels.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def merge_statistics(item: dict, path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        frames = data["frame"].astype(np.int64)
        entry, cross = int(item["merge_zone_entry_frame"]), int(item["mainline_cross_frame"])
        active = (frames >= entry) & (frames < cross)
        if not active.any():
            raise ValueError(f"{item['sample_id']} has no raw merge frames")
        valid_ttc = active & (data["min_ttc_valid"] > 0)
        conflict = np.maximum.reduce([
            data["current_front_lateral_conflict"],
            data["target_main_front_lateral_conflict"],
            data["target_main_rear_lateral_conflict"],
        ])
        main_neighbour = (data["target_main_front_track_id"] >= 0) | (data["target_main_rear_track_id"] >= 0)
        return {
            "merge_frames": int(active.sum()),
            "has_valid_ttc_in_merge": bool(valid_ttc.any()),
            "min_valid_ttc_in_merge_s": float(data["min_ttc"][valid_ttc].min()) if valid_ttc.any() else 999.0,
            "merge_local_density_mean": float(data["local_same_direction_count"][active].mean()),
            "merge_lateral_conflict_fraction": float(conflict[active].mean()),
            "merge_mainline_neighbour_fraction": float(main_neighbour[active].mean()),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Triage raw sidecar counterfactual candidates")
    parser.add_argument("--seed-pool", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--per-location", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_location < 3:
        raise ValueError("--per-location must be at least three")
    source = json.loads(args.seed_pool.read_text(encoding="utf-8"))
    by_location: dict[int, list[dict]] = defaultdict(list)
    for item in source["selections"]["train"]:
        path = args.sidecar_root / "train" / f"loc{item['location_id']}" / f"rec{int(item['recording_id']):02d}" / f"track{item['track_id']}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        by_location[int(item["location_id"])].append({**item, **merge_statistics(item, path)})

    selected: list[dict] = []
    priority = (
        ("lowest_valid_ttc", lambda row: (row["min_valid_ttc_in_merge_s"], row["sample_id"])),
        ("highest_density", lambda row: (-row["merge_local_density_mean"], row["sample_id"])),
        ("highest_lateral_conflict", lambda row: (-row["merge_lateral_conflict_fraction"], row["sample_id"])),
        ("highest_mainline_neighbour_presence", lambda row: (-row["merge_mainline_neighbour_fraction"], row["sample_id"])),
        ("remaining_context", lambda row: (
            row["min_valid_ttc_in_merge_s"], -row["merge_local_density_mean"],
            -row["merge_lateral_conflict_fraction"], row["sample_id"])),
    )
    for location_id, rows in sorted(by_location.items()):
        chosen_ids: set[str] = set()
        for stratum, key in priority:
            for row in sorted(rows, key=key):
                if row["sample_id"] in chosen_ids:
                    continue
                selected.append({**row, "counterfactual_triage_stratum": stratum})
                chosen_ids.add(row["sample_id"])
                break
            if len(chosen_ids) >= args.per_location:
                break
        # The named extrema above cover five complementary contexts.  If a
        # larger pool is requested, fill deterministically from the same
        # multi-objective ordering rather than silently returning too few.
        if len(chosen_ids) < args.per_location:
            _, remaining_key = priority[-1]
            for row in sorted(rows, key=remaining_key):
                if row["sample_id"] in chosen_ids:
                    continue
                selected.append({**row, "counterfactual_triage_stratum": "remaining_context"})
                chosen_ids.add(row["sample_id"])
                if len(chosen_ids) >= args.per_location:
                    break
        if len(chosen_ids) != args.per_location:
            raise RuntimeError(f"loc{location_id}: selected {len(chosen_ids)}/{args.per_location}")

    summary = {
        "samples": len(selected),
        "by_location": dict(sorted(Counter(row["location_id"] for row in selected).items())),
        "by_triage_stratum": dict(sorted(Counter(row["counterfactual_triage_stratum"] for row in selected).items())),
        "with_valid_ttc": sum(row["has_valid_ttc_in_merge"] for row in selected),
    }
    payload = {
        "schema_version": 1,
        "purpose": "train-only risk-context candidates for bounded counterfactual simulation; not a collision-labelled dataset",
        "source_seed_pool": str(args.seed_pool),
        "source_sidecars": str(args.sidecar_root),
        "selection_rule": "per location, choose distinct extrema of TTC, density, lateral conflict, mainline-neighbour presence, then deterministic remaining context",
        "summary": summary,
        "selections": {"train": selected},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
