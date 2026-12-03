#!/usr/bin/env python3
"""Launch closed-loop exiD reference-PID diagnostics in isolated processes.

MetaDrive/Panda3D carries global engine state, so this driver intentionally
uses one child Python process per trajectory.  It supports resumable 105-item
smoke-screening runs without filling the server disk with BEV images.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
SINGLE_RUNNER = THIS_DIR / "run_pid_reference_rollout.py"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def aggregate(rows: list[dict]) -> dict:
    completed = [row for row in rows if row["status"] in {"completed", "resumed"}]
    result: dict[str, object] = {
        "requested": len(rows),
        "completed": len(completed),
        "failed": sum(row["status"] == "failed" for row in rows),
    }
    if completed:
        result.update({
            "collision": sum(bool(row["summary"]["collision"]) for row in completed),
            "out_of_road": sum(bool(row["summary"]["out_of_road"]) for row in completed),
            "stable_entry_reached": sum(bool(row["summary"]["reached_reference_stable_entry"]) for row in completed),
            "mean_position_error_m": sum(float(row["summary"]["mean_position_error_m"]) for row in completed) / len(completed),
            "mean_p95_position_error_m": sum(float(row["summary"]["p95_position_error_m"]) for row in completed) / len(completed),
        })
    by_location: dict[str, dict] = {}
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[int(row["item"]["location_id"])].append(row)
    for loc, loc_rows in sorted(grouped.items()):
        loc_done = [row for row in loc_rows if row["status"] in {"completed", "resumed"}]
        by_location[str(loc)] = {
            "requested": len(loc_rows), "completed": len(loc_done),
            "failed": sum(row["status"] == "failed" for row in loc_rows),
            "collision": sum(bool(row["summary"]["collision"]) for row in loc_done),
            "out_of_road": sum(bool(row["summary"]["out_of_road"]) for row in loc_done),
            "stable_entry_reached": sum(bool(row["summary"]["reached_reference_stable_entry"]) for row in loc_done),
        }
    result["by_location"] = by_location
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable isolated-process batch for exiD PID diagnostics")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    parser.add_argument("--locations", type=int, nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--capture-images", action="store_true", help="Only use for small manual-review batches.")
    parser.add_argument("--overwrite", action="store_true", help="Rerun samples with an existing summary JSON.")
    parser.add_argument("--lookahead-m", type=float, default=8.0)
    parser.add_argument("--speed-kp", type=float, default=0.45)
    parser.add_argument("--speed-ki", type=float, default=0.10)
    parser.add_argument("--speed-kd", type=float, default=0.05)
    parser.add_argument("--progress-speed-gain", type=float, default=0.0)
    parser.add_argument("--progress-speed-cap", type=float, default=2.0)
    parser.add_argument("--export-sequence-dir", type=Path,
                        help="Optional compact RGB/action sequence cache directory shared by child rollouts.")
    parser.add_argument("--sequence-image-size", type=int, default=160)
    parser.add_argument("--sequence-stride", type=int, default=2)
    args = parser.parse_args()

    selection = read_json(args.selection)
    wanted_locs = set(args.locations) if args.locations else None
    items = [
        item for split, group in selection["selections"].items() if split in args.splits
        for item in group if wanted_locs is None or int(item["location_id"]) in wanted_locs
    ]
    items.sort(key=lambda item: (int(item["location_id"]), item["sample_id"]))
    if args.limit is not None:
        items = items[:args.limit]
    if not items:
        raise ValueError("No selected items after split/location filtering")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.output_dir / "child_logs"
    log_dir.mkdir(exist_ok=True)
    report_path = args.output_dir / "batch_summary.json"
    rows: list[dict] = []
    started = time.time()
    for index, item in enumerate(items, start=1):
        sample_id = item["sample_id"]
        summary_path = args.output_dir / f"{sample_id}_pid_summary.json"
        if summary_path.exists() and not args.overwrite:
            rows.append({"item": item, "status": "resumed", "summary": read_json(summary_path), "elapsed_s": 0.0})
        else:
            command = [
                sys.executable, str(SINGLE_RUNNER), "--selection", str(args.selection),
                "--sample-id", sample_id, "--data-dir", str(args.data_dir), "--output-dir", str(args.output_dir),
                "--lookahead-m", str(args.lookahead_m), "--speed-kp", str(args.speed_kp),
                "--speed-ki", str(args.speed_ki), "--speed-kd", str(args.speed_kd),
                "--progress-speed-gain", str(args.progress_speed_gain),
                "--progress-speed-cap", str(args.progress_speed_cap),
            ]
            if args.capture_images:
                command.append("--capture-images")
            if args.export_sequence_dir is not None:
                command += [
                    "--export-sequence-dir", str(args.export_sequence_dir),
                    "--sequence-image-size", str(args.sequence_image_size),
                    "--sequence-stride", str(args.sequence_stride),
                ]
            step_started = time.time()
            result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            elapsed = time.time() - step_started
            (log_dir / f"{sample_id}.log").write_text(result.stdout, encoding="utf-8")
            if result.returncode == 0 and summary_path.exists():
                rows.append({"item": item, "status": "completed", "summary": read_json(summary_path), "elapsed_s": elapsed})
            else:
                rows.append({
                    "item": item, "status": "failed", "returncode": result.returncode,
                    "elapsed_s": elapsed, "log": str(log_dir / f"{sample_id}.log"),
                    "log_tail": result.stdout[-2000:],
                })
        report = {
            "schema_version": 1,
            "kind": "isolated_process_closed_loop_reference_pid_batch",
            "not_true_merge_success": True,
            "selection": str(args.selection), "data_dir": str(args.data_dir),
            "capture_images": args.capture_images,
            "compact_sequence_export": None if args.export_sequence_dir is None else {
                "directory": str(args.export_sequence_dir),
                "image_size_px": args.sequence_image_size,
                "stride_steps": args.sequence_stride,
                "reward_status": "unlabeled_do_not_train_reward_head",
            },
            "control": {
                "lookahead_m": args.lookahead_m,
                "speed_pid_gains": {"kp": args.speed_kp, "ki": args.speed_ki, "kd": args.speed_kd},
                "progress_speed_feedback": {"gain_mps_per_m": args.progress_speed_gain, "cap_mps": args.progress_speed_cap},
            },
            "elapsed_s": time.time() - started,
            "aggregate": aggregate(rows), "rows": rows,
        }
        write_json(report_path, report)
        print(f"[{index}/{len(items)}] {sample_id}: {rows[-1]['status']}", flush=True)
    print(json.dumps(report["aggregate"], ensure_ascii=False))


if __name__ == "__main__":
    main()
