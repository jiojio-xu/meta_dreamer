"""Render selected ramp-to-main trajectory density per exiD location."""
from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


def map_lines(net_path: Path):
    root = ET.parse(net_path).getroot()
    normal, internal = [], []
    for edge in root.findall("edge"):
        target = internal if edge.get("function") == "internal" else normal
        for lane in edge.findall("lane"):
            raw = lane.get("shape", "").split()
            if len(raw) >= 2:
                target.append(np.asarray([[float(v) for v in point.split(",")[:2]] for point in raw]))
    return normal, internal


def read_tracks(csv_path: Path, selected: dict[int, int], stable_frames: int, stride: int) -> list[np.ndarray]:
    frames: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            track_id = int(row["trackId"])
            if track_id in selected:
                frames[track_id].append((int(row["frame"]), float(row["xCenter"]), float(row["yCenter"])))
    result = []
    for track_id, values in frames.items():
        values.sort()
        end = min(len(values), selected[track_id] + stable_frames + 1)
        sampled = values[:end:stride]
        if sampled:
            result.append(np.asarray([[x, y] for _, x, y in sampled], dtype=np.float64))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制人工筛选汇入轨迹的空间分布")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-csv-dir", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stable-frames", type=int, default=20)
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_loc_rec: dict[int, dict[int, dict[int, int]]] = defaultdict(lambda: defaultdict(dict))
    for item in manifest["selected"]:
        by_loc_rec[int(item["location_id"])][int(item["recording_id"])][int(item["track_id"])] = int(item["merge_idx"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for loc in range(7):
        trajectories = []
        for recording_id, selected in sorted(by_loc_rec[loc].items()):
            trajectories.extend(read_tracks(args.raw_csv_dir / f"{recording_id:02d}_tracks.csv", selected, args.stable_frames, args.stride))
        points = np.concatenate(trajectories) if trajectories else np.empty((0, 2))
        normal, internal = map_lines(args.map_dir / f"exid_loc{loc}_orig.net.xml")
        fig, ax = plt.subplots(figsize=(9, 8), dpi=180)
        for shape in normal:
            ax.plot(shape[:, 0], shape[:, 1], color="#cfd8dc", linewidth=0.5, zorder=1)
        for shape in internal:
            ax.plot(shape[:, 0], shape[:, 1], color="#9ea7ad", linewidth=0.35, linestyle="--", zorder=1)
        if len(points):
            density = ax.hexbin(points[:, 0], points[:, 1], gridsize=75, mincnt=1, cmap="magma", norm=LogNorm(), alpha=0.88, zorder=2)
            fig.colorbar(density, ax=ax, shrink=0.78, label=f"sampled trajectory points (every {args.stride} frames)")
            pad = 45.0
            ax.set_xlim(points[:, 0].min() - pad, points[:, 0].max() + pad)
            ax.set_ylim(points[:, 1].min() - pad, points[:, 1].max() + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"loc{loc}: selected ramp-to-main trajectory distribution (n={len(trajectories)})")
        ax.set_xlabel("X (m, SUMO/exiD coordinate)")
        ax.set_ylabel("Y (m, SUMO/exiD coordinate)")
        fig.tight_layout()
        fig.savefig(args.output_dir / f"loc{loc}_selected_merge_trajectory_distribution_v1.png", bbox_inches="tight")
        plt.close(fig)
        print(f"loc{loc}: trajectories={len(trajectories)} points={len(points)}", flush=True)


if __name__ == "__main__":
    main()
