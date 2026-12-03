#!/usr/bin/env python3
"""Select deterministic, stratified train seeds and bounded perturbation jobs."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


INTERVENTIONS = (
    ("brake25", 25, 0.0, -0.60),
    ("brake75", 75, 0.0, -1.00),
    ("steer_pos50", 50, +0.40, 0.0),
    ("steer_neg50", 50, -0.40, 0.0),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Select fixed train-only counterfactual PID jobs")
    parser.add_argument("--state-index", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds-per-location", type=int, default=1,
                        help="1 gives the original lowest-TTC selection; >1 adds density/conflict strata")
    args = parser.parse_args()

    index = json.loads(args.state_index.read_text(encoding="utf-8"))
    candidates: dict[int, list[dict]] = defaultdict(list)
    for record in index["records"]:
        if record["split"] != "train":
            continue
        path = args.state_dir / record["state_file"]
        with np.load(path, allow_pickle=False) as data:
            phase_one = data["phase"] == 1
            valid_ttc = data["min_ttc_valid"] > 0
            active = phase_one & valid_ttc
            # Seeds must have an actual merge interval.  Use +inf if no
            # TTC-valid conflict exists, keeping selection deterministic.
            # Keep JSON portable: an explicit availability flag is preferable
            # to serialising NaN/Infinity for scenes with no TTC-valid pair.
            has_valid_ttc = bool(active.any())
            min_ttc = float(data["min_ttc"][active].min()) if has_valid_ttc else 999.0
            phase_frames = data["frame"][phase_one]
            if not len(phase_frames):
                continue
            local_density = float(data["local_same_direction_count"][phase_one].mean())
            lateral_conflict = np.maximum.reduce([
                data["current_front_lateral_conflict"],
                data["target_main_front_lateral_conflict"],
                data["target_main_rear_lateral_conflict"],
            ])
            conflict_fraction = float(lateral_conflict[phase_one].mean())
        candidates[int(record["location_id"])].append({
            **record, "has_valid_ttc_in_merge": has_valid_ttc,
            "min_valid_ttc_in_merge_s": min_ttc,
            "merge_local_density_mean": local_density,
            "merge_lateral_conflict_fraction": conflict_fraction,
            "corridor_entry_frame": int(phase_frames[0]),
        })

    if args.seeds_per_location < 1:
        raise ValueError("--seeds-per-location must be positive")
    selected = []
    for location_id in sorted(candidates):
        rows = candidates[location_id]
        # The ordering supplies complementary stress contexts. Ties use sample
        # id, hence selection is independent of filesystem order.
        ordered_groups = (
            ("lowest_valid_ttc", sorted(rows, key=lambda row: (row["min_valid_ttc_in_merge_s"], row["sample_id"]))),
            ("highest_density", sorted(rows, key=lambda row: (-row["merge_local_density_mean"], row["sample_id"]))),
            ("highest_lateral_conflict", sorted(rows, key=lambda row: (-row["merge_lateral_conflict_fraction"], row["sample_id"]))),
            ("remaining_risk_context", sorted(rows, key=lambda row: (
                row["min_valid_ttc_in_merge_s"], -row["merge_local_density_mean"],
                -row["merge_lateral_conflict_fraction"], row["sample_id"]))),
        )
        chosen_ids: set[str] = set()
        for stratum, ordered in ordered_groups:
            for row in ordered:
                if row["sample_id"] in chosen_ids:
                    continue
                selected.append({**row, "selection_stratum": stratum})
                chosen_ids.add(row["sample_id"])
                break
            if len(chosen_ids) >= args.seeds_per_location:
                break
        if len(chosen_ids) < args.seeds_per_location:
            raise ValueError(f"loc{location_id} has only {len(chosen_ids)} eligible seeds")
    if {row["location_id"] for row in selected} != {0, 2, 4, 5, 6}:
        raise ValueError("Expected eligible train seeds for locations 0/2/4/5/6")

    jobs = []
    for seed in selected:
        for name, duration, steer, throttle in INTERVENTIONS:
            jobs.append({
                "job_id": f"{seed['sample_id']}__{name}",
                "sample_id": seed["sample_id"], "location_id": seed["location_id"],
                "split": "train", "seed_min_valid_ttc_in_merge_s": seed["min_valid_ttc_in_merge_s"],
                "anchor": "corridor_entry", "duration_steps": duration,
                "steer_delta": steer, "throttle_delta": throttle,
            })
    payload = {
        "schema_version": 1,
        "kind": "train_only_bounded_pid_counterfactual_jobs",
        "selection_rule": "lowest-TTC, highest-density, then highest-lateral-conflict merge seeds per train location; fixed intervention grid",
        "seeds_per_location": args.seeds_per_location,
        "scope": "train locations 0/2/4/5/6 only; val/test excluded",
        "seeds": selected,
        "jobs": jobs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seeds": len(selected), "jobs": len(jobs), "sample_ids": [row["sample_id"] for row in selected]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
