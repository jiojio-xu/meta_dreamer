#!/usr/bin/env python3
"""Materialise a fixed bounded-intervention grid from selected train seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


INTERVENTIONS = (
    ("brake25", 25, 0.0, -0.60),
    ("brake75", 75, 0.0, -1.00),
    ("steer_pos50", 50, +0.40, 0.0),
    ("steer_neg50", 50, -0.40, 0.0),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train-only bounded counterfactual job grid")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    seeds = selection["selections"]["train"]
    if not seeds or any(row.get("split") != "train" for row in seeds):
        raise ValueError("selection must contain non-empty train-only seeds")
    jobs = []
    for seed in seeds:
        for name, duration, steer, throttle in INTERVENTIONS:
            jobs.append({
                "job_id": f"{seed['sample_id']}__{name}",
                "sample_id": seed["sample_id"], "location_id": int(seed["location_id"]),
                "split": "train", "anchor": "corridor_entry",
                "duration_steps": duration, "steer_delta": steer, "throttle_delta": throttle,
                "seed_context": {
                    key: seed[key] for key in (
                        "counterfactual_seed_stratum", "counterfactual_triage_stratum",
                        "has_valid_ttc_in_merge", "min_valid_ttc_in_merge_s",
                        "merge_local_density_mean", "merge_lateral_conflict_fraction",
                        "merge_mainline_neighbour_fraction",
                    ) if key in seed
                },
            })
    payload = {
        "schema_version": 1,
        "kind": "train_only_bounded_pid_counterfactual_jobs",
        "source_selection": str(args.selection),
        "scope": "train locations only; fixed intervention grid; val/test excluded",
        "interventions": [{"name": name, "duration_steps": duration, "steer_delta": steer, "throttle_delta": throttle}
                          for name, duration, steer, throttle in INTERVENTIONS],
        "seeds": seeds,
        "jobs": jobs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seeds": len(seeds), "jobs": len(jobs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
