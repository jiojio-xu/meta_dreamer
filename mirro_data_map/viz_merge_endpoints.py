#!/usr/bin/env python3
"""
使用新 merge_idx (SUMO on-ramp endpoint 最近帧) 绘制各 Location 汇入场景图。

地图渲染风格与 plot_merge_scenes.py fig1_scenes 一致：
  - SUMO 车道宽度多边形绘制道路
  - 蓝色高亮 on-ramp edges
  - 红色星号标注 endpoint（汇入点）
  - 采样轨迹 + 新 merge point (橙色)

用法:
    python mirro_data_map/viz_merge_endpoints.py
    python mirro_data_map/viz_merge_endpoints.py --loc 0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "SimSun", "STSong"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "lines.linewidth": 1.5,
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "text.color": "black",
})

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

SUMO_HOME = os.environ.get(
    "SUMO_HOME",
    "/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO/share/sumo",
)
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
os.environ["SUMO_HOME"] = SUMO_HOME
import sumolib

EXID_DIR = "/Users/jiojio/Downloads/exiD-dataset-v2.1.zip/exiD-dataset-v2.1"
DATA_DIR = os.path.join(EXID_DIR, "data")

CACHE_PATH = os.path.join(os.path.dirname(__file__), "exid_merge_cache.json")
ENDPOINTS_PATH = os.path.join(os.path.dirname(__file__), "exid_merge_endpoints.json")
OUT_DIR = os.path.join(REPO_ROOT, "docs", "thesis_figures", "merge_verify")
os.makedirs(OUT_DIR, exist_ok=True)

LOC_NAMES = {
    0: "cologne_butzweiler", 1: "cologne_fortiib", 2: "aachen_brand",
    3: "bergheim_roemer", 4: "cologne_klettenberg", 5: "aachen_laurensberg",
    6: "merzenich_rather",
}
TRAIN_LOCS = {0, 2, 4, 5, 6}

# ── 配色 (与 plot_merge_scenes.py 一致) ──
C_RAMP = "#4A7FD4"
C_MERGE_POINT = "#F8CA9C"
C_POST_MERGE = "#C3DDF1"
C_ROAD_EDGE = "#576E90"
C_ROAD_FILL = "#EDF3F4"
C_ENDPOINT = "#E74C3C"


def _lane_polygon(shape, width):
    n = len(shape)
    if n < 2:
        return None, None
    hw = max(width, 1.5) / 2.0
    left, right = [], []
    for i in range(n):
        if i == 0:
            dx, dy = shape[1][0] - shape[0][0], shape[1][1] - shape[0][1]
        elif i == n - 1:
            dx, dy = shape[-1][0] - shape[-2][0], shape[-1][1] - shape[-2][1]
        else:
            dx, dy = shape[i+1][0] - shape[i-1][0], shape[i+1][1] - shape[i-1][1]
        length = math.hypot(dx, dy)
        nx, ny = (-dy / length, dx / length) if length > 1e-6 else (0.0, 1.0)
        left.append((shape[i][0] + nx * hw, shape[i][1] + ny * hw))
        right.append((shape[i][0] - nx * hw, shape[i][1] - ny * hw))
    px = [p[0] for p in left] + [p[0] for p in reversed(right)]
    py = [p[1] for p in left] + [p[1] for p in reversed(right)]
    return px, py


def draw_road_network(ax, net):
    for edge in net.getEdges():
        for lane in edge.getLanes():
            shape = lane.getShape()
            if len(shape) < 2:
                continue
            px, py = _lane_polygon(shape, lane.getWidth())
            if px is None:
                continue
            ax.fill(px, py, color=C_ROAD_FILL, alpha=0.6, linewidth=0)
            ax.plot(px + [px[0]], py + [py[0]], color=C_ROAD_EDGE, linewidth=0.3, alpha=0.4)


def draw_ramp_highlight(ax, net, onramp_edge_ids):
    for edge in net.getEdges():
        if edge.getID() not in onramp_edge_ids:
            continue
        for lane in edge.getLanes():
            shape = lane.getShape()
            if len(shape) < 2:
                continue
            px, py = _lane_polygon(shape, lane.getWidth())
            if px is None:
                continue
            ax.fill(px, py, color=C_RAMP, alpha=0.45, linewidth=0)
            ax.plot(px + [px[0]], py + [py[0]], color=C_RAMP, linewidth=1.2, alpha=0.7)


def load_trajectory_coords(rid, tid):
    csv_path = os.path.join(DATA_DIR, f"{rid:02d}_tracks.csv")
    df = pd.read_csv(csv_path, low_memory=False)
    ego = df[df["trackId"] == tid].sort_values("frame")
    return np.column_stack([
        ego["xCenter"].values.astype(np.float64),
        ego["yCenter"].values.astype(np.float64),
    ])


def get_net_xml(loc_id):
    return os.path.join(os.path.dirname(__file__), f"exid_loc{loc_id}_orig.net.xml")


def compute_merge_idx(coords, endpoint_coords):
    """找到轨迹上离最近 endpoint 的帧 = 新 merge_idx."""
    min_dists = np.full(len(coords), np.inf)
    for ep in endpoint_coords:
        dists = np.sqrt(np.sum((coords - ep) ** 2, axis=1))
        min_dists = np.minimum(min_dists, dists)
    return int(np.argmin(min_dists)), float(min_dists.min())


def plot_location(loc_id, cache, endpoints_data, n_traj=30):
    """绘制与 fig1_scenes 一致风格的地图 + 新 merge_idx 轨迹。"""
    name = LOC_NAMES[loc_id]
    net_xml = get_net_xml(loc_id)
    net = sumolib.net.readNet(net_xml, withInternal=True)

    # Endpoints
    eps_dict = endpoints_data.get(str(loc_id), {}).get("onramp_edges", {})
    onramp_edges = set(eps_dict.keys())
    endpoint_coords = np.array([v["endpoint"] for v in eps_dict.values()])

    # 从缓存采样轨迹
    loc_entries = cache.get(str(loc_id), [])
    n_traj_total = len(loc_entries)
    rng = np.random.RandomState(42)
    n_show = min(n_traj, n_traj_total)
    if n_show > 0:
        sample = [loc_entries[i] for i in rng.choice(n_traj_total, n_show, replace=False)]
    else:
        sample = []

    # 加载轨迹坐标 + 计算新 merge_idx
    trajs = []
    for entry in sample:
        try:
            coords = load_trajectory_coords(entry["rid"], entry["tid"])
            new_mi, dist = compute_merge_idx(coords, endpoint_coords)
            trajs.append({"coords": coords, "merge_idx": new_mi, "dist": dist})
        except Exception:
            continue

    print(f"  {len(trajs)} trajectories loaded, {len(endpoint_coords)} endpoints")

    if not trajs:
        return None

    # 裁剪范围
    all_x = np.concatenate([t["coords"][:, 0] for t in trajs])
    all_y = np.concatenate([t["coords"][:, 1] for t in trajs])
    xlo, xhi = np.percentile(all_x, [2, 98])
    ylo, yhi = np.percentile(all_y, [2, 98])
    pad = 80
    xlo, xhi = xlo - pad, xhi + pad
    ylo, yhi = ylo - pad, yhi + pad

    aspect = (yhi - ylo) / (xhi - xlo)
    figw, figh = 10, max(8, 10 * aspect)
    if figh > 8:
        figw, figh = 8 / aspect, 8

    fig, ax = plt.subplots(figsize=(figw, figh))

    # 道路网络
    draw_road_network(ax, net)

    # on-ramp 高亮
    if onramp_edges:
        draw_ramp_highlight(ax, net, onramp_edges)

    # 汇入点 = endpoint 本身（一个 on-ramp 一个汇入点）
    for ep in endpoint_coords:
        ax.plot(ep[0], ep[1], ".", color=C_MERGE_POINT, markersize=8, alpha=0.9, zorder=10,
                markeredgecolor="darkorange", markeredgewidth=0.5)

    # 轨迹（按新 merge_idx 分色）
    dists = []
    for t in trajs:
        coords, mi = t["coords"], t["merge_idx"]
        x, y = coords[:, 0], coords[:, 1]
        T = len(coords)
        dists.append(t["dist"])

        if mi > 0:
            ax.plot(x[:mi+1], y[:mi+1], color=C_POST_MERGE, linewidth=0.3, alpha=0.4)
        if mi < T - 1:
            ax.plot(x[mi:], y[mi:], color=C_RAMP, linewidth=0.3, alpha=0.4)

    mean_dist = np.mean(dists) if dists else 0

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_aspect("equal")
    ax.axis("off")

    split = "Train" if loc_id in TRAIN_LOCS else "Test"

    legend_handles = [
        mpatches.Patch(facecolor=C_ROAD_FILL, label="Highway", alpha=0.7, edgecolor=C_ROAD_EDGE),
        mpatches.Patch(color=C_RAMP, label="On-ramp", alpha=0.7),
        mpatches.Patch(color=C_MERGE_POINT, label=f"Merge Point (n={n_traj_total}, "
                      f"dist={mean_dist:.1f}m)", alpha=0.9),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8,
              framealpha=0.9, edgecolor="#ccc")

    ax.set_title(f"Location {loc_id}: {name} [{split}]  |  "
                 f"{n_traj_total} merge trajectories, {len(onramp_edges)} on-ramp edges",
                 fontsize=12, pad=10)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loc", type=int, default=None)
    parser.add_argument("--n-traj", type=int, default=30, help="轨迹采样数")
    args = parser.parse_args()

    with open(CACHE_PATH) as f:
        cache = json.load(f)
    with open(ENDPOINTS_PATH) as f:
        endpoints = json.load(f)

    locs = [args.loc] if args.loc is not None else list(range(7))

    for loc_id in locs:
        print(f"Loc {loc_id}: {LOC_NAMES[loc_id]} ...")
        fig = plot_location(loc_id, cache, endpoints, n_traj=args.n_traj)
        if fig is None:
            print("  SKIP (no trajectories)")
            continue
        path = os.path.join(OUT_DIR, f"loc{loc_id}_merge_scene_v2.png")
        fig.savefig(path)
        plt.close(fig)
        print(f"  -> {path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
