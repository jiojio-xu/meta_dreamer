#!/usr/bin/env python3
"""Create a split-safe manifest for compact closed-loop visual sequences."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/val/test manifest for compact PID image sequences")
    parser.add_argument("--batch-summary", type=Path, required=True)
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    batch = read_json(args.batch_summary)
    sequence_dir = args.sequence_dir.resolve()
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for row in batch["rows"]:
        if row["status"] not in {"completed", "resumed"}:
            continue
        summary = row["summary"]
        if summary["collision"] or summary["out_of_road"] or not summary["reached_reference_stable_entry"]:
            continue
        item = row["item"]
        split = item["split"]
        if split not in splits:
            raise ValueError(f"Unsupported split {split!r} in {item['sample_id']}")
        filename = f"{item['sample_id']}_closed_loop_sequence.npz"
        path = sequence_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        splits[split].append({
            "sample_id": item["sample_id"], "location_id": int(item["location_id"]),
            "recording_id": int(item["recording_id"]), "track_id": int(item["track_id"]),
            "sequence_file": filename,
            "source": "closed_loop_reference_pid_v2_progress015",
        })
    for rows in splits.values():
        rows.sort(key=lambda row: (row["location_id"], row["sample_id"]))
    counts = {split: len(rows) for split, rows in splits.items()}
    locations = {
        split: {str(loc): n for loc, n in sorted(Counter(row["location_id"] for row in rows).items())}
        for split, rows in splits.items()
    }
    payload = {
        "schema_version": 1,
        "kind": "compact_closed_loop_pid_sequence_manifest",
        "sequence_root": str(sequence_dir),
        "reward_contract": "unlabeled_do_not_train_reward_head",
        "use_contract": (
            "train only uses train entries; val and test remain held out. "
            "Images/actions are closed-loop PID diagnostics, not human action labels."
        ),
        "summary": {"split_counts": counts, "location_counts": locations},
        "splits": splits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))
    if counts != {"train": 75, "val": 15, "test": 15}:
        raise SystemExit(f"Unexpected split counts: {counts}")


if __name__ == "__main__":
    main()
