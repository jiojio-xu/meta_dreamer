"""Extract compact labelled raw-track windows for a human-review sample."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


NUMERIC_FIELDS = ("xCenter", "yCenter", "heading", "width", "length", "xVelocity", "yVelocity", "xAcceleration", "yAcceleration", "laneletId", "laneChange")


def number(row: dict[str, str], field: str) -> float:
    value = row.get(field, "")
    return float(value) if value not in ("", None) else np.nan


def main() -> None:
    parser = argparse.ArgumentParser(description="提取人工复核样本的紧凑原始状态窗口")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--raw-csv-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pre-frames", type=int, default=75, help="merge 前帧数；25 Hz 下 75 帧约 3 s")
    parser.add_argument("--post-frames", type=int, default=75, help="merge 后帧数；25 Hz 下 75 帧约 3 s")
    parser.add_argument("--full-post", action="store_true",
                        help="从 cache 锚点前 pre-frames 一直保留到原始轨迹结束；用于全量阶段判定")
    parser.add_argument("--no-context", action="store_true",
                        help="不保存三个标记帧的周边车辆；全量阶段初判只需 ego，关键车辆将在通过筛选后单独提取")
    args = parser.parse_args()
    samples = json.loads(args.samples.read_text(encoding="utf-8"))["samples"]
    by_recording: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        by_recording[int(sample["recording_id"])].append(sample)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for recording_id, wanted in sorted(by_recording.items()):
        csv_path = args.raw_csv_dir / f"{recording_id:02d}_tracks.csv"
        rows_by_track: dict[int, list[dict[str, str]]] = defaultdict(list)
        wanted_ids = {int(sample["track_id"]) for sample in wanted}
        # Pass 1 only retains requested ego tracks.  The prior implementation
        # stored every row and performed an O(rows × requested-tracks) search;
        # that is fine for 55 examples but impractical for 7k trajectories.
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                track_id = int(row["trackId"])
                if track_id in wanted_ids:
                    rows_by_track[track_id].append(row)
        windows: dict[int, tuple[list[dict[str, str]], int, int, int, int]] = {}
        marker_frames: set[int] = set()
        for sample in wanted:
            track_id = int(sample["track_id"])
            rows = sorted(rows_by_track[track_id], key=lambda row: int(row["frame"]))
            if not rows:
                raise RuntimeError(f"track not found: {sample['sample_id']} in {csv_path}")
            merge_idx = min(max(int(sample["merge_idx_cache"]), 0), len(rows) - 1)
            lo = max(0, merge_idx - args.pre_frames)
            hi = len(rows) if args.full_post else min(len(rows), merge_idx + args.post_frames + 1)
            window = rows[lo:hi]
            merge_frame = int(rows[merge_idx]["frame"])
            track_marker_frames = (int(window[0]["frame"]), merge_frame, int(window[-1]["frame"]))
            marker_frames.update(track_marker_frames)
            windows[track_id] = (window, merge_frame, merge_idx - lo, lo, hi)
        # Pass 2 retains traffic only on the three frame markers per requested
        # ego.  This keeps contextual vehicles for later TTC/key-neighbour
        # computation without duplicating complete recordings in memory.
        context_by_frame: dict[int, list[dict[str, str]]] = defaultdict(list)
        if not args.no_context:
            with csv_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    frame = int(row["frame"])
                    if frame in marker_frames:
                        context_by_frame[frame].append(row)
        for sample in wanted:
            track_id = int(sample["track_id"])
            window, merge_frame, relative_merge, lo, hi = windows[track_id]
            marker_set = {int(window[0]["frame"]), merge_frame, int(window[-1]["frame"])}
            context = ([] if args.no_context else
                       [row for frame in marker_set for row in context_by_frame[frame]
                        if int(row["trackId"]) != track_id])
            output = args.output_dir / f"loc{sample['location_id']}" / f"rec{recording_id:02d}" / f"track{track_id}.npz"
            output.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "frame": np.asarray([int(row["frame"]) for row in window], dtype=np.int32),
                "merge_frame_cache": np.asarray(merge_frame, dtype=np.int32),
                "merge_idx_cache_relative": np.asarray(relative_merge, dtype=np.int32),
                "start_lane_id": np.asarray(sample["start_lane_id"]),
                "sample_id": np.asarray(sample["sample_id"]),
                "location_id": np.asarray(sample["location_id"], dtype=np.int16),
                "recording_id": np.asarray(recording_id, dtype=np.int16),
                "track_id": np.asarray(track_id, dtype=np.int32),
                "context_frame": np.asarray([int(row["frame"]) for row in context], dtype=np.int32),
                "context_track_id": np.asarray([int(row["trackId"]) for row in context], dtype=np.int32),
                "context_x": np.asarray([number(row, "xCenter") for row in context], dtype=np.float32),
                "context_y": np.asarray([number(row, "yCenter") for row in context], dtype=np.float32),
            }
            for field in NUMERIC_FIELDS:
                payload[field] = np.asarray([number(row, field) for row in window], dtype=np.float32)
            np.savez_compressed(output, **payload)
            index.append({**sample, "data_path": output.relative_to(args.output_dir).as_posix(), "n_frames": len(window), "merge_frame_cache": merge_frame})
    (args.output_dir / "extraction_index.json").write_text(json.dumps({"samples": index}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"extracted={len(index)} output={args.output_dir}")


if __name__ == "__main__":
    main()
