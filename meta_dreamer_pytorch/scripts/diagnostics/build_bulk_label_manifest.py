"""Turn the approved merge population into a deterministic bulk label manifest.

The output intentionally follows the review-sample schema so the same compact
raw-window extraction, phase labelling and plotting code can be used for a
small audit sample and the complete population without changing semantics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="由最终候选清单生成全量阶段标注输入")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.manifest.read_text(encoding="utf-8"))
    samples = []
    for record in sorted(source["selected"], key=lambda row: (
        int(row["location_id"]), int(row["recording_id"]), int(row["track_id"])
    )):
        loc, rec, track = (int(record[key]) for key in ("location_id", "recording_id", "track_id"))
        samples.append({
            "sample_id": f"loc{loc}_rec{rec:02d}_track{track}",
            "location_id": loc,
            "recording_id": rec,
            "track_id": track,
            "start_lane_id": record["start_lane_id"],
            "start_edge_id": record["start_edge_id"],
            "merge_idx_cache": int(record["merge_idx"]),
            "selection_status": record["status"],
            "review_status": "bulk_unreviewed",
            "review_labels": {},
        })
    payload = {
        "schema_version": 1,
        "purpose": "complete approved ramp-to-main population for deterministic phase labels",
        "source_manifest": str(args.manifest),
        "sampling": {"method": "all_selected", "n": len(samples)},
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"bulk_samples={len(samples)} output={args.output}")


if __name__ == "__main__":
    main()
