#!/usr/bin/env python3
"""Evaluate PID rollout positions with Lanelet2 geometry, not reference time."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_pipeline.merge_semantics import MapSemanticResolver


def main() -> None:
    parser = argparse.ArgumentParser(description="Map-semantic success evaluation for PID rollouts")
    parser.add_argument("--batch-summary", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--lanelet-dir", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--stable-mainline-steps", type=int, default=25)
    parser.add_argument("--counterfactual", action="store_true", help="Read nested job directories from a counterfactual batch")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    batch = json.loads(args.batch_summary.read_text(encoding="utf-8"))
    maps: dict[int, MapSemanticResolver] = {}
    records = []
    for row in batch["rows"]:
        if row["status"] not in {"completed", "resumed"}:
            continue
        summary = row["summary"]
        item = summary["sample"] if args.counterfactual else row["item"]
        loc, sample_id = int(item["location_id"]), item["sample_id"]
        if loc not in maps:
            maps[loc] = MapSemanticResolver.from_files(
                args.lanelet_dir / f"location{loc}.osm", args.map_dir / f"exid_loc{loc}_orig.net.xml"
            )
        rollout_dir = args.rollout_dir / row["job"]["job_id"] if args.counterfactual else args.rollout_dir
        with np.load(rollout_dir / f"{sample_id}_pid_rollout.npz", allow_pickle=False) as rollout:
            position = rollout["position_m"].astype(np.float64)
            collisions = rollout["collision"].astype(bool)
            out_of_roads = rollout["out_of_road"].astype(bool)
        raw_position = position - np.asarray(summary["reference_coordinate_offset_m"], dtype=np.float64)
        states = [maps[loc].classify(point) for point in raw_position]
        streak = 0; first_mainline = None; success_step = None
        for step, state in enumerate(states):
            if state == "mainline":
                first_mainline = step if first_mainline is None else first_mainline
                streak += 1
                if streak >= args.stable_mainline_steps and success_step is None:
                    success_step = step
            else:
                streak = 0
        collision_steps = np.flatnonzero(collisions)
        out_steps = np.flatnonzero(out_of_roads)
        terminal_step = min(
            [int(step) for step in (collision_steps[:1].tolist() + out_steps[:1].tolist())],
            default=None,
        )
        # A confirmed success is terminal for the online task.  Events in a
        # diagnostic rollout *after* that instant must not retrospectively
        # negate it; actual online collection ends at this confirmation.
        if success_step is not None and (terminal_step is None or success_step < terminal_step):
            outcome = "semantic_success"
        elif collision_steps.size:
            outcome = "collision"
        elif out_steps.size:
            outcome = "out_of_road"
        else:
            outcome = "timeout_or_no_semantic_success"
        records.append({"sample_id": sample_id, "job_id": row["job"]["job_id"] if args.counterfactual else None,
                        "location_id": loc, "split": item["split"], "outcome": outcome,
                        "semantic_success": outcome == "semantic_success", "first_mainline_step": first_mainline,
                        "confirmed_success_step": success_step, "semantic_state_counts": dict(Counter(states)),
                        "first_terminal_step": terminal_step,
                        "reference_stable_entry_reached": bool(summary["reached_reference_stable_entry"])})
    payload = {"schema_version": 1, "kind": "lanelet_polygon_semantic_pid_evaluation", "stable_mainline_steps": args.stable_mainline_steps,
               "reference_time_independent": True,
               "coordinate_contract": "Lanelet UTM -> SUMO netOffset -> same convBoundary-centred frame used by MetaDrive ScenarioEnv",
               "summary": {"episodes": len(records), "outcomes": dict(Counter(r["outcome"] for r in records))}, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
