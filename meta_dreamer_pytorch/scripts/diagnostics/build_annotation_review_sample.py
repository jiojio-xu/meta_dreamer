"""Create a small, stratified and editable review set from a merge manifest."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="从最终 manifest 分层抽取人工复核样本")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-start-lane", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    groups: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for record in manifest["selected"]:
        groups[(int(record["location_id"]), record["start_lane_id"])].append(record)
    rng = random.Random(args.seed)
    samples = []
    for (loc, lane), records in sorted(groups.items()):
        records = sorted(records, key=lambda item: (item["recording_id"], item["track_id"]))
        chosen = records if len(records) <= args.per_start_lane else rng.sample(records, args.per_start_lane)
        for rank, record in enumerate(sorted(chosen, key=lambda item: (item["recording_id"], item["track_id"])), 1):
            samples.append({
                "sample_id": f"loc{loc}_rec{int(record['recording_id']):02d}_track{int(record['track_id'])}",
                "sample_rank_within_start_lane": rank,
                "location_id": loc,
                "recording_id": int(record["recording_id"]),
                "track_id": int(record["track_id"]),
                "start_lane_id": record["start_lane_id"],
                "start_edge_id": record["start_edge_id"],
                "merge_idx_cache": int(record["merge_idx"]),
                "selection_status": record["status"],
                "review_status": "pending",
                "review_labels": {
                    "is_true_ramp_to_main_merge": None,
                    "merge_start_frame": None,
                    "first_outer_mainroad_frame": None,
                    "stable_mainroad_frame": None,
                    "post_merge_inner_lane_change": None,
                    "inner_lane_change_frame": None,
                    "episode_end_frame": None,
                    "reject_reason": "",
                    "notes": ""
                }
            })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "purpose": "small stratified human-review set before bulk image collection",
        "source_manifest": str(args.manifest),
        "sampling": {"per_start_lane": args.per_start_lane, "seed": args.seed},
        "samples": samples,
    }
    (args.output_dir / "samples.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = [
        "sample_id", "location_id", "recording_id", "track_id", "start_lane_id", "merge_idx_cache",
        "selection_status", "review_status", "is_true_ramp_to_main_merge", "merge_start_frame",
        "first_outer_mainroad_frame", "stable_mainroad_frame", "post_merge_inner_lane_change",
        "inner_lane_change_frame", "episode_end_frame", "reject_reason", "notes"
    ]
    with (args.output_dir / "review_labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in samples:
            labels = item["review_labels"]
            writer.writerow({
                **{key: item.get(key, "") for key in columns},
                **labels,
            })
    summary = {f"loc{loc}/{lane}": len(items) for (loc, lane), items in sorted(groups.items())}
    (args.output_dir / "sampling_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"sampled={len(samples)} groups={len(groups)} output={args.output_dir}")


if __name__ == "__main__":
    main()
