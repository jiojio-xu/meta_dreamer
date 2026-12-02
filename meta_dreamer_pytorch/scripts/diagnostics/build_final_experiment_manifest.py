"""Freeze split-specific episode manifests from audited merge-phase labels."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


VERIFIED = {
    "auxiliary_to_mainline_completed",
    "direct_mainline_entry",
    "terminal_connector_merge_completed",
}
CENSORED = "review_mainline_entry_observed_censored"
QUARANTINE = "review_no_mainline_cross_observed"


def compact(row: dict) -> dict:
    return {
        key: row.get(key) for key in (
            "sample_id", "location_id", "recording_id", "track_id", "start_lane_id", "data_path",
            "n_frames", "phase_label", "merge_zone_entry_frame", "mainline_cross_frame",
            "mainline_stable_frame", "completion_type",
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="从最终阶段标签冻结实验 split manifest")
    parser.add_argument("--phase-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-locations", nargs="+", type=int, default=[0, 2, 4, 5, 6])
    parser.add_argument("--val-locations", nargs="+", type=int, default=[1])
    parser.add_argument("--test-locations", nargs="+", type=int, default=[3])
    args = parser.parse_args()
    labels = json.loads(args.phase_labels.read_text(encoding="utf-8"))["samples"]
    policy = {
        "train": set(args.train_locations), "val": set(args.val_locations), "test": set(args.test_locations),
    }
    overlap = (policy["train"] & policy["val"]) | (policy["train"] & policy["test"]) | (policy["val"] & policy["test"])
    if overlap:
        raise ValueError(f"location split overlap: {sorted(overlap)}")
    result = {split: {"verified_completion": [], "censored_prefix_only": [], "quarantine": []} for split in policy}
    unknown = []
    for row in labels:
        split = next((name for name, locs in policy.items() if int(row["location_id"]) in locs), None)
        if split is None:
            unknown.append(row["sample_id"]); continue
        item = compact(row)
        if row["phase_label"] in VERIFIED:
            result[split]["verified_completion"].append(item)
        elif row["phase_label"] == CENSORED:
            result[split]["censored_prefix_only"].append(item)
        elif row["phase_label"] == QUARANTINE:
            result[split]["quarantine"].append(item)
        else:
            raise ValueError(f"unexpected phase label: {row['phase_label']}")
    summary = {
        split: {bucket: len(rows) for bucket, rows in buckets.items()}
        for split, buckets in result.items()
    }
    payload = {
        "schema_version": 1,
        "purpose": "final audited on-ramp-only episode split for world-model, counterfactual and online sidecar work",
        "source_phase_labels": str(args.phase_labels),
        "split_policy": {name: sorted(locs) for name, locs in policy.items()},
        "usage_policy": {
            "verified_completion": "eligible for completion, safety and reward supervision",
            "censored_prefix_only": "may provide prefix dynamics only; never completion/reward terminal supervision",
            "quarantine": "excluded from training and evaluation until map/trajectory review resolves it",
        },
        "summary": summary,
        "unassigned_sample_ids": unknown,
        "splits": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
