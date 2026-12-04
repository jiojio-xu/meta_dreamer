#!/usr/bin/env python3
"""Run train-only bounded PID counterfactual jobs in isolated processes."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


RUNNER = Path(__file__).resolve().parent / "run_pid_reference_rollout.py"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def aggregate(rows: list[dict]) -> dict:
    done = [row for row in rows if row["status"] in {"completed", "resumed"}]
    outcomes = Counter(row["summary"]["end_reason"] for row in done)
    by_location: dict[str, Counter] = defaultdict(Counter)
    for row in done:
        by_location[str(row["job"]["location_id"])][row["summary"]["end_reason"]] += 1
    return {
        "requested": len(rows), "completed": len(done), "failed": sum(row["status"] == "failed" for row in rows),
        "collision": sum(bool(row["summary"]["collision"]) for row in done),
        "out_of_road": sum(bool(row["summary"]["out_of_road"]) for row in done),
        "outcomes": dict(sorted(outcomes.items())),
        "by_location": {key: dict(value) for key, value in sorted(by_location.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated-process bounded PID counterfactual batch")
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--progress-speed-gain", type=float, default=0.15)
    parser.add_argument("--progress-speed-cap", type=float, default=2.0)
    parser.add_argument("--capture-safety", action="store_true")
    parser.add_argument("--capture-contacts", action="store_true")
    args = parser.parse_args()

    spec = read(args.jobs)
    jobs = spec["jobs"]
    if any(job.get("split") != "train" for job in jobs):
        raise ValueError("Counterfactual batch only accepts train jobs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "batch_summary.json"
    rows: list[dict] = []
    started = time.time()
    for index, job in enumerate(jobs, start=1):
        job_dir = args.output_dir / job["job_id"]
        summary_path = job_dir / f"{job['sample_id']}_pid_summary.json"
        if summary_path.exists():
            rows.append({"job": job, "status": "resumed", "summary": read(summary_path), "elapsed_s": 0.0})
        else:
            job_dir.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, str(RUNNER), "--selection", str(args.selection), "--sample-id", job["sample_id"],
                "--data-dir", str(args.data_dir), "--output-dir", str(job_dir),
                "--progress-speed-gain", str(args.progress_speed_gain), "--progress-speed-cap", str(args.progress_speed_cap),
                "--perturb-anchor", job["anchor"], "--perturb-duration-steps", str(job["duration_steps"]),
                "--perturb-steer-delta", str(job["steer_delta"]), "--perturb-throttle-delta", str(job["throttle_delta"]),
            ]
            if args.capture_safety:
                command.append("--capture-safety")
            if args.capture_contacts:
                command.append("--capture-contacts")
            began = time.time()
            result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (job_dir / "runner.log").write_text(result.stdout, encoding="utf-8")
            if result.returncode == 0 and summary_path.exists():
                rows.append({"job": job, "status": "completed", "summary": read(summary_path), "elapsed_s": time.time() - began})
            else:
                rows.append({"job": job, "status": "failed", "elapsed_s": time.time() - began, "returncode": result.returncode, "log_tail": result.stdout[-2000:]})
        report = {
            "schema_version": 1, "kind": "train_only_bounded_pid_counterfactual_batch",
            "jobs": str(args.jobs), "selection": str(args.selection), "elapsed_s": time.time() - started,
            "aggregate": aggregate(rows), "rows": rows,
        }
        write(report_path, report)
        print(f"[{index}/{len(jobs)}] {job['job_id']}: {rows[-1]['status']}", flush=True)
    print(json.dumps(report["aggregate"], ensure_ascii=False))


if __name__ == "__main__":
    main()
