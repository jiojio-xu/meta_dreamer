"""Deterministically sample phase-labelled trajectories per exiD location."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="按 loc 从指定阶段标签中确定性抽样")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--phase-labels", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True, help="允许抽样的 phase_label")
    parser.add_argument("--per-location", type=int, default=18)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = json.loads(args.samples.read_text(encoding="utf-8"))["samples"]
    allowed = set(args.labels)
    phase_by_id = {
        row["sample_id"]: row["phase_label"]
        for row in json.loads(args.phase_labels.read_text(encoding="utf-8"))["samples"]
        if row["phase_label"] in allowed
    }
    grouped: dict[int, list[dict]] = {}
    for row in source:
        phase = phase_by_id.get(row["sample_id"])
        if phase is not None:
            grouped.setdefault(int(row["location_id"]), []).append({**row, "phase_label": phase})

    sampled, available = [], {}
    for loc, rows in sorted(grouped.items()):
        ranked = sorted(
            rows,
            key=lambda row: hashlib.sha256(f"{args.seed}:{row['sample_id']}".encode()).hexdigest(),
        )
        available[str(loc)] = len(ranked)
        sampled.extend(ranked[:args.per_location])
    payload = {
        "schema_version": 1,
        "purpose": "deterministic correct-merge review samples by location",
        "source_samples": str(args.samples),
        "source_phase_labels": str(args.phase_labels),
        "eligible_phase_labels": sorted(allowed),
        "sampling": {"method": "sha256 sample-id rank", "seed": args.seed, "per_location": args.per_location},
        "available_by_location": available,
        "selected_by_location": dict(sorted(Counter(str(row["location_id"]) for row in sampled).items())),
        "samples": sampled,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["selected_by_location"], ensure_ascii=False), f"n={len(sampled)}")


if __name__ == "__main__":
    main()
