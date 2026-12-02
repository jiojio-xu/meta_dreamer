"""Compute audited, ego-local traffic density around verified merge events.

Unlike the legacy selector, this counts same-direction traffic within a fixed
metric radius of the ego vehicle.  It is intentionally CPU-only and streams
one raw exiD recording at a time.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


VERIFIED = {
    "auxiliary_to_mainline_completed",
    "direct_mainline_entry",
    "terminal_connector_merge_completed",
}


def number(row: dict[str, str], name: str, fallback: float = float("nan")) -> float:
    raw = row.get(name, "")
    try:
        return float(raw) if raw not in (None, "") else fallback
    except ValueError:
        return fallback


def flush_frame(rows: list[dict[str, str]], requests: list[dict], radius_m: float, cosine_threshold: float) -> None:
    """Compute one density value per requested ego at this frame."""
    by_id = {int(row["trackId"]): row for row in rows}
    states = []
    for row in rows:
        heading = math.radians(number(row, "heading"))
        states.append((
            int(row["trackId"]), number(row, "xCenter"), number(row, "yCenter"),
            math.cos(heading), math.sin(heading),
        ))
    for request in requests:
        ego = by_id.get(request["track_id"])
        if ego is None:
            continue
        ex, ey = number(ego, "xCenter"), number(ego, "yCenter")
        heading = math.radians(number(ego, "heading"))
        hx, hy = math.cos(heading), math.sin(heading)
        count = 0
        for tid, x, y, ox, oy in states:
            if tid == request["track_id"]:
                continue
            if (x - ex) ** 2 + (y - ey) ** 2 > radius_m ** 2:
                continue
            if hx * ox + hy * oy >= cosine_threshold:
                count += 1
        request["counts"].append(count)


def main() -> None:
    parser = argparse.ArgumentParser(description="按最终汇入标签计算局部同向交通密度")
    parser.add_argument("--phase-labels", type=Path, required=True)
    parser.add_argument("--raw-csv-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-frames", type=int, default=50, help="anchor 前后帧数；25 Hz 下 50=2 秒")
    parser.add_argument("--radius-m", type=float, default=80.0)
    parser.add_argument("--cosine-threshold", type=float, default=0.5, help="同向夹角阈值 cos(60°)")
    args = parser.parse_args()
    labels = json.loads(args.phase_labels.read_text(encoding="utf-8"))["samples"]
    selected = []
    for item in labels:
        if item["phase_label"] not in VERIFIED:
            continue
        anchor = item.get("mainline_cross_frame") or item.get("merge_zone_entry_frame")
        if anchor is None:
            continue
        selected.append({
            "sample_id": item["sample_id"], "location_id": int(item["location_id"]),
            "recording_id": int(item["recording_id"]), "track_id": int(item["track_id"]),
            "phase_label": item["phase_label"], "anchor_frame": int(anchor), "counts": [],
        })
    by_recording: dict[int, list[dict]] = defaultdict(list)
    for item in selected:
        by_recording[item["recording_id"]].append(item)

    for recording_id, items in sorted(by_recording.items()):
        requested_by_frame: dict[int, list[dict]] = defaultdict(list)
        for item in items:
            for frame in range(item["anchor_frame"] - args.window_frames, item["anchor_frame"] + args.window_frames + 1):
                if frame >= 0:
                    requested_by_frame[frame].append(item)
        csv_path = args.raw_csv_dir / f"{recording_id:02d}_tracks.csv"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        # exiD CSVs are grouped by track rather than frame.  Retain only rows
        # at requested anchor-window frames, then aggregate explicitly by
        # frame; streaming frame-boundary logic would silently yield zeros.
        rows_by_frame: dict[int, list[dict[str, str]]] = defaultdict(list)
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                frame = int(row["frame"])
                if frame in requested_by_frame:
                    rows_by_frame[frame].append(row)
        for frame, requests in requested_by_frame.items():
            flush_frame(rows_by_frame.get(frame, []), requests, args.radius_m, args.cosine_threshold)
        print(f"recording={recording_id:02d} samples={len(items)}", flush=True)

    profiles = []
    for item in selected:
        values = item.pop("counts")
        if not values:
            continue
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        profiles.append({
            **item,
            "observed_frames": len(values),
            "local_same_direction_density_mean": round(mean, 6),
            "local_same_direction_density_std": round(math.sqrt(variance), 6),
            "local_same_direction_density_max": max(values),
        })
    summary = {
        "eligible_verified_episodes": len(selected), "profiles_written": len(profiles),
        "by_location": dict(sorted(Counter(item["location_id"] for item in profiles).items())),
    }
    payload = {
        "schema_version": 1,
        "purpose": "audited ego-local same-direction density around merge anchor",
        "source_phase_labels": str(args.phase_labels),
        "definition": {
            "anchor": "verified mainline-cross frame; corridor-entry fallback",
            "window_frames_each_side": args.window_frames,
            "radius_m": args.radius_m,
            "same_direction": f"heading cosine >= {args.cosine_threshold}",
        },
        "summary": summary,
        "profiles": profiles,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
