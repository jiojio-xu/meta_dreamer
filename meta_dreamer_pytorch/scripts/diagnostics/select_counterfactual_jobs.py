#!/usr/bin/env python3
"""Select deterministic, low-TTC train seeds and bounded perturbation jobs."""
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
            min_ttc = float(data["min_ttc"][active].min()) if active.any() else float("inf")
            phase_frames = data["frame"][phase_one]
            if not len(phase_frames):
                continue
        candidates[int(record["location_id"])].append({
            **record, "min_valid_ttc_in_merge_s": min_ttc,
            "corridor_entry_frame": int(phase_frames[0]),
        })

    selected = []
    for location_id in sorted(candidates):
        # Ties use sample id, making the selection independent of filesystem order.
        selected.append(min(candidates[location_id], key=lambda row: (row["min_valid_ttc_in_merge_s"], row["sample_id"])))
    if {row["location_id"] for row in selected} != {0, 2, 4, 5, 6}:
        raise ValueError("Expected one eligible train seed for each location 0/2/4/5/6")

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
        "selection_rule": "one lowest valid TTC seed during phase=merge per train location; fixed intervention grid",
        "scope": "train locations 0/2/4/5/6 only; val/test excluded",
        "seeds": selected,
        "jobs": jobs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seeds": len(selected), "jobs": len(jobs), "sample_ids": [row["sample_id"] for row in selected]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
