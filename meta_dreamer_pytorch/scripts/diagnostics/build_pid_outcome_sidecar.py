#!/usr/bin/env python3
"""Derive training-use masks from closed-loop reference-PID batch outcomes.

The result deliberately separates a PID collision from an offline human-label
failure: the original human trajectory remains valid observational data, while
the controller's applied-action segment is not an expert imitation target.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build online-use masks from PID rollout outcomes")
    parser.add_argument("--batch-summary", type=Path, required=True)
    parser.add_argument("--collision-context", type=Path,
                        help="Optional collision-geometry audit for the same rollout batch.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    batch = json.loads(args.batch_summary.read_text(encoding="utf-8"))
    collision_context = (
        json.loads(args.collision_context.read_text(encoding="utf-8"))
        if args.collision_context is not None else {"collisions": []}
    )
    collision_by_id = {row["sample_id"]: row for row in collision_context["collisions"]}
    records = []
    for row in batch["rows"]:
        item = row["item"]
        status = row["status"]
        if status not in {"completed", "resumed"}:
            use = "rollout_execution_failed"
            summary = None
        else:
            summary = row["summary"]
            if summary["collision"]:
                use = "pid_collision_control_failure"
            elif summary["out_of_road"]:
                use = "pid_out_of_road_control_failure"
            elif not summary["reached_reference_stable_entry"]:
                use = "pid_missing_reference_entry"
            else:
                use = "pid_diagnostic_pass"
        # A context from another rollout configuration must never be attached
        # merely because it has the same sample id.
        collision_detail = collision_by_id.get(item["sample_id"]) if use == "pid_collision_control_failure" else None
        records.append({
            "sample_id": item["sample_id"], "location_id": int(item["location_id"]), "split": item["split"],
            "pid_outcome": use,
            "eligible_for_pid_applied_action_imitation": use == "pid_diagnostic_pass",
            "eligible_for_risk_or_collision_learning": use != "rollout_execution_failed",
            "eligible_for_offline_human_trajectory_learning": True,
            "summary": summary,
            "collision_context": collision_detail,
        })
    counts = Counter(record["pid_outcome"] for record in records)
    by_location = defaultdict(Counter)
    for record in records:
        by_location[str(record["location_id"])][record["pid_outcome"]] += 1
    payload = {
        "schema_version": 1,
        "kind": "closed_loop_reference_pid_outcome_sidecar",
        "scope": "105-item density-balanced online smoke-screening set only",
        "critical_interpretation": (
            "PID failures do not invalidate the offline human trajectory. They are excluded only from "
            "PID applied-action imitation and retained as risk/collision corner cases."
        ),
        "summary": {"n": len(records), "outcomes": dict(sorted(counts.items())), "by_location": {key: dict(value) for key, value in sorted(by_location.items())}},
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
