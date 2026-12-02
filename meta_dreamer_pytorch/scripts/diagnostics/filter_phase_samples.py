"""Select phase-labelled samples for rendering or a downstream data split."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="按阶段标签导出样本子集")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--phase-labels", type=Path, required=True)
    parser.add_argument("--prefix", default="review_", help="保留 phase_label 以此开头的样本")
    parser.add_argument("--label", default=None, help="可选：仅保留完全等于该 phase_label 的样本")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    phases = json.loads(args.phase_labels.read_text(encoding="utf-8"))["samples"]
    if args.label is not None:
        accepted = {
            row["sample_id"]: row["phase_label"] for row in phases
            if row["phase_label"] == args.label
        }
    else:
        accepted = {
            row["sample_id"]: row["phase_label"] for row in phases
            if row["phase_label"].startswith(args.prefix)
        }
    result = []
    for row in samples["samples"]:
        if row["sample_id"] in accepted:
            result.append({**row, "phase_label": accepted[row["sample_id"]]})
    payload = {
        "schema_version": 1,
        "purpose": "phase-filtered rendering and review subset",
        "source_samples": str(args.samples),
        "source_phase_labels": str(args.phase_labels),
        "filter": {"phase_label": args.label} if args.label is not None else {"phase_label_prefix": args.prefix},
        "summary": dict(sorted(Counter(row["phase_label"] for row in result).items())),
        "samples": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False), f"n={len(result)}")


if __name__ == "__main__":
    main()
