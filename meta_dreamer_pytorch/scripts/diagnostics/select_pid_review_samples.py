#!/usr/bin/env python3
"""Select reproducible visual-review cases from an isolated PID batch report.

Selects the largest P95 tracking error and the median-error completed case per
location, plus every physical failure.  The result is a compact JSON input for
rerunning the single-sample controller with ``--capture-images``.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rank_key(row: dict) -> tuple[float, str]:
    summary = row["summary"]
    return float(summary["p95_position_error_m"]), row["item"]["sample_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose representative and difficult PID visual-review samples")
    parser.add_argument("--batch-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.batch_summary.read_text(encoding="utf-8"))
    finished = [row for row in report["rows"] if row["status"] in {"completed", "resumed"}]
    by_location: dict[int, list[dict]] = defaultdict(list)
    for row in finished:
        by_location[int(row["item"]["location_id"])].append(row)

    selected: dict[str, dict] = {}
    for loc, rows in sorted(by_location.items()):
        ordered = sorted(rows, key=rank_key)
        for reason, row in (("median_p95_tracking_error", ordered[len(ordered) // 2]), ("max_p95_tracking_error", ordered[-1])):
            sample_id = row["item"]["sample_id"]
            selected.setdefault(sample_id, {
                "sample_id": sample_id, "location_id": loc, "reasons": [],
                "summary": row["summary"], "item": row["item"],
            })["reasons"].append(reason)
    for row in finished:
        summary = row["summary"]
        if summary["collision"] or summary["out_of_road"] or not summary["reached_reference_stable_entry"]:
            sample_id = row["item"]["sample_id"]
            selected.setdefault(sample_id, {
                "sample_id": sample_id, "location_id": int(row["item"]["location_id"]), "reasons": [],
                "summary": summary, "item": row["item"],
            })["reasons"].append("physical_failure_or_missing_reference_entry")
    payload = {
        "schema_version": 1,
        "source_batch_summary": str(args.batch_summary),
        "selection_rule": "per location: median and max P95 position error; add every collision/out_of_road/missing-reference-entry case",
        "n_batch_completed": len(finished),
        "n_review_samples": len(selected),
        "review_samples": sorted(selected.values(), key=lambda row: (row["location_id"], row["sample_id"])),
    }
    write_json(args.output, payload)
    print(json.dumps({"n_batch_completed": len(finished), "n_review_samples": len(selected)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
