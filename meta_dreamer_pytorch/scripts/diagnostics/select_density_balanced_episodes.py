"""Create reproducible low/mid/high traffic selections from audited profiles."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def rank_terciles(rows: list[dict]) -> dict[str, str]:
    ranked = sorted(rows, key=lambda row: (row["local_same_direction_density_mean"], row["sample_id"]))
    n = len(ranked)
    result = {}
    for index, row in enumerate(ranked):
        result[row["sample_id"]] = "Low" if index < n // 3 else "Mid" if index < 2 * n // 3 else "High"
    return result


def deterministic_pick(rows: list[dict], count: int, seed: int) -> list[dict]:
    ranked = sorted(rows, key=lambda row: hashlib.sha256(f"{seed}:{row['sample_id']}".encode()).hexdigest())
    return ranked[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description="按审计后局部交通密度均衡抽取在线评估轨迹")
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--experiment-manifest", type=Path, required=True)
    parser.add_argument("--per-location", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_location < 3 or args.per_location % 3:
        raise ValueError("--per-location must be a positive multiple of 3")
    profiles = {row["sample_id"]: row for row in json.loads(args.profiles.read_text(encoding="utf-8"))["profiles"]}
    manifest = json.loads(args.experiment_manifest.read_text(encoding="utf-8"))
    pools = {
        split: rows["verified_completion"]
        for split, rows in manifest["splits"].items()
    }
    train_ids = {row["sample_id"] for row in pools["train"]}
    train_values = sorted(profiles[sample_id]["local_same_direction_density_mean"] for sample_id in train_ids)
    q1 = train_values[(len(train_values) - 1) // 3]
    q2 = train_values[(2 * (len(train_values) - 1)) // 3]
    merged = {}
    for split, rows in pools.items():
        for row in rows:
            profile = profiles.get(row["sample_id"])
            if profile is None:
                raise KeyError(f"missing density profile: {row['sample_id']}")
            value = profile["local_same_direction_density_mean"]
            global_bin = "Low" if value <= q1 else "Mid" if value <= q2 else "High"
            merged[row["sample_id"]] = {**row, **profile, "density_bin_train_global": global_bin, "split": split}
    within_bins = {}
    for split, rows in pools.items():
        by_location: dict[int, list[dict]] = {}
        for row in rows:
            item = merged[row["sample_id"]]
            by_location.setdefault(int(item["location_id"]), []).append(item)
        for loc_rows in by_location.values():
            within_bins.update(rank_terciles(loc_rows))
    for sample_id, density_bin in within_bins.items():
        merged[sample_id]["density_bin_within_location"] = density_bin
    selected = {}
    per_bin = args.per_location // 3
    for split, rows in pools.items():
        by_location: dict[int, list[dict]] = {}
        for row in rows:
            item = merged[row["sample_id"]]
            by_location.setdefault(int(item["location_id"]), []).append(item)
        selected[split] = []
        for loc, loc_rows in sorted(by_location.items()):
            for density_bin in ("Low", "Mid", "High"):
                candidates = [row for row in loc_rows if row["density_bin_within_location"] == density_bin]
                selected[split].extend(deterministic_pick(candidates, per_bin, args.seed))
    summary = {
        split: {
            "n": len(rows),
            "by_location": dict(sorted(Counter(row["location_id"] for row in rows).items())),
            "by_within_location_bin": dict(sorted(Counter(row["density_bin_within_location"] for row in rows).items())),
            "by_train_global_bin": dict(sorted(Counter(row["density_bin_train_global"] for row in rows).items())),
        }
        for split, rows in selected.items()
    }
    payload = {
        "schema_version": 1,
        "purpose": "small-resource density-balanced online screening/evaluation episodes from final on-ramp-only data",
        "source_profiles": str(args.profiles),
        "source_experiment_manifest": str(args.experiment_manifest),
        "definition": {
            "selection": "equal low/mid/high within-location terciles; deterministic SHA-256 sample-id rank",
            "reporting": "global low/mid/high thresholds fitted on verified training episodes only",
            "train_global_tercile_thresholds": {"low_to_mid": q1, "mid_to_high": q2},
            "seed": args.seed, "per_location": args.per_location,
        },
        "summary": summary,
        "selections": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
