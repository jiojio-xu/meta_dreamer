"""Render bilingual, per-location key-neighbour/TTC audit sheets.

The input is the compact pilot sidecar.  Raw CSV is used only to draw the
selected neighbour trajectories around a critical frame; it is never copied
into the figure artifact.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# The CPU extraction server ships this CJK-capable font.
plt.rcParams["font.family"] = "Droid Sans Fallback"
plt.rcParams["axes.unicode_minus"] = False


TEXT = {
    "zh": {
        "title": "loc{loc}：关键邻车与 TTC 抽查（每个局部密度层 1 条）",
        "spatial": "空间关系：关键帧 ±2 s", "time": "安全时间序列", "frame": "帧",
        "ttc": "最小 TTC（s）", "ego": "自车轨迹", "front": "目标主路前车",
        "rear": "目标主路后车", "current": "当前车道前车", "focus": "关键帧",
        "none": "无有效 TTC 对", "density": "局部密度", "min_ttc": "最小TTC",
    },
    "en": {
        "title": "loc{loc}: key-neighbour and TTC audit (one per local-density stratum)",
        "spatial": "Spatial relation: critical frame ±2 s", "time": "Safety time series", "frame": "frame",
        "ttc": "minimum TTC (s)", "ego": "ego trajectory", "front": "target-mainline front",
        "rear": "target-mainline rear", "current": "current-lane front", "focus": "critical frame",
        "none": "no closing conflict pair", "density": "local density", "min_ttc": "min TTC",
    },
}
COLORS = {"ego": "#2166ac", "front": "#e66101", "rear": "#1b9e77", "current": "#984ea3"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--sidecar-root", type=Path, required=True)
    p.add_argument("--raw-csv-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def selected_examples(selection: dict) -> dict[int, list[dict]]:
    by_loc_bin: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for split_rows in selection["selections"].values():
        for row in split_rows:
            by_loc_bin[(int(row["location_id"]), row["density_bin_within_location"])].append(row)
    result = defaultdict(list)
    for (loc, density_bin), rows in sorted(by_loc_bin.items()):
        # Stable ordering makes the figure auditable regardless of dict order.
        result[loc].append(sorted(rows, key=lambda r: r["sample_id"])[0])
    return result


def raw_tracks(path: Path, track_ids: set[int], lo: int, hi: int) -> dict[int, list[tuple[int, float, float]]]:
    tracks = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tid, frame = int(row["trackId"]), int(row["frame"])
            if tid in track_ids and lo <= frame <= hi:
                tracks[tid].append((frame, float(row["xCenter"]), float(row["yCenter"])))
    return tracks


def critical_index(data: np.lib.npyio.NpzFile) -> int:
    valid = data["min_ttc_valid"] > 0
    if valid.any():
        return int(np.where(valid, data["min_ttc"], np.inf).argmin())
    stable = int(data["completion_frame"])
    return int(np.abs(data["frame"] - stable).argmin()) if stable >= 0 else len(data["frame"]) // 2


def plot_location(loc: int, examples: list[dict], sidecar_root: Path, raw_dir: Path, out_dir: Path, language: str) -> None:
    t = TEXT[language]
    fig, axes = plt.subplots(2, len(examples), figsize=(5.0 * len(examples), 7.8), constrained_layout=True)
    if len(examples) == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for col, item in enumerate(examples):
        sidecar = np.load(sidecar_root / item["split"] / f"loc{loc}" / f"rec{int(item['recording_id']):02d}" / f"track{int(item['track_id'])}.npz")
        i = critical_index(sidecar); frames = sidecar["frame"]; focus = int(frames[i])
        ids = {int(item["track_id"])}
        labels = [("front", int(sidecar["target_main_front_track_id"][i])),
                  ("rear", int(sidecar["target_main_rear_track_id"][i])),
                  ("current", int(sidecar["current_front_track_id"][i]))]
        ids.update(track_id for _, track_id in labels if track_id >= 0)
        tracks = raw_tracks(raw_dir / f"{int(item['recording_id']):02d}_tracks.csv", ids, focus - 50, focus + 50)
        ax = axes[0, col]
        ego = tracks.get(int(item["track_id"]), [])
        if ego:
            xy = np.asarray([(x, y) for _, x, y in ego])
            ax.plot(xy[:, 0], xy[:, 1], color=COLORS["ego"], lw=2.8, label=t["ego"])
            idx = min(range(len(ego)), key=lambda k: abs(ego[k][0] - focus))
            ax.scatter(xy[idx, 0], xy[idx, 1], color=COLORS["ego"], s=42, zorder=4, marker="o", label=t["focus"])
        for kind, track_id in labels:
            if track_id < 0 or not tracks.get(track_id):
                continue
            xy = np.asarray([(x, y) for _, x, y in tracks[track_id]])
            ax.plot(xy[:, 0], xy[:, 1], color=COLORS[kind], lw=2.0, alpha=.85, label=t[kind])
            idx = min(range(len(tracks[track_id])), key=lambda k: abs(tracks[track_id][k][0] - focus))
            ax.scatter(xy[idx, 0], xy[idx, 1], color=COLORS[kind], s=40, zorder=4, marker="s")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=.2); ax.set_title(f"{item['sample_id']} | {item['density_bin_within_location']}\n{t['density']}={item['local_same_direction_density_mean']:.2f}, {t['min_ttc']}={sidecar['min_ttc'][i]:.2f}s", fontsize=9)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.text(.02, .98, t["spatial"], transform=ax.transAxes, va="top", fontsize=8)
        if col == 0:
            ax.legend(loc="best", fontsize=7, frameon=True)
        ax = axes[1, col]
        rel = frames - focus
        window = np.abs(rel) <= 50  # exiD tracks are sampled at 25 Hz.
        rel_window = rel[window]
        valid_min = sidecar["min_ttc_valid"].astype(bool)
        ax.plot(rel_window, np.where(valid_min[window], sidecar["min_ttc"][window], np.nan), color="#222222", lw=1.8, label=t["ttc"])
        ax.axvline(0, color=COLORS["ego"], ls="--", lw=1.2, label=t["focus"])
        for name, arr, color in [("front", sidecar["target_main_front"], COLORS["front"]), ("rear", sidecar["target_main_rear"], COLORS["rear"]), ("current", sidecar["current_front"], COLORS["current"])]:
            valid = (arr[:, 3] > 0) & window
            ax.plot(rel[valid], arr[valid, 2], color=color, lw=1.0, alpha=.8, label=t[name])
        ax.set_ylim(0, 10.3); ax.grid(alpha=.2); ax.set_xlabel(f"{t['frame']} relative to critical frame"); ax.set_ylabel(t["ttc"])
        ax.text(.02, .96, t["time"], transform=ax.transAxes, va="top", fontsize=8)
        if col == 0:
            ax.legend(loc="best", fontsize=7, frameon=True)
    fig.suptitle(t["title"].format(loc=loc), fontsize=14)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"loc{loc}_key_neighbour_ttc_audit_{language}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args(); selection = json.loads(args.selection.read_text(encoding="utf-8"))
    sampled = selected_examples(selection)
    for loc, examples in sorted(sampled.items()):
        for language in ("zh", "en"):
            plot_location(loc, examples, args.sidecar_root, args.raw_csv_dir, args.output_dir, language)
    (args.output_dir / "README.md").write_text(
        "# Key-neighbour/TTC audit figures\n\n"
        "Source: `final_density_balanced_online_selection_v1.json`; sidecar schema v1. "
        "For each location, one fixed-seed sample from each within-location local-density stratum is shown. "
        "Critical frame is the minimum valid TTC frame, otherwise stable-entry/midpoint fallback.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
