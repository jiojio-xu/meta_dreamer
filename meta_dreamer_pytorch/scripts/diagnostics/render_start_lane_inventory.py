"""Render numbered SUMO start lanes from ``audit_start_lanes.py`` output."""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def read_map(net_path: Path) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, np.ndarray]]:
    root = ET.parse(net_path).getroot()
    normal, internal, lanes = [], [], {}
    for edge in root.findall("edge"):
        target = internal if edge.get("function") == "internal" else normal
        for lane in edge.findall("lane"):
            raw = lane.get("shape", "").split()
            if len(raw) < 2:
                continue
            shape = np.asarray([[float(v) for v in point.split(",")[:2]] for point in raw])
            target.append(shape)
            if edge.get("function") != "internal":
                lanes[lane.get("id", "")] = shape
    return normal, internal, lanes


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制候选轨迹的起始 SUMO lane 编号")
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--location", type=int, help="仅绘制一个 location，便于人工判读重叠编号")
    parser.add_argument("--counts-in-legend", action="store_true",
                        help="图上仅标 lane ID，将 n 放到彩色图例，适合起始 lane 较密集的位置")
    parser.add_argument("--candidate-edge-config", type=Path,
                        help="merge_endpoints.json；提供后仅标注该旧候选走廊内的起始 lane")
    args = parser.parse_args()
    report = json.loads(args.inventory.read_text(encoding="utf-8"))
    candidate_edges = None
    if args.candidate_edge_config:
        config = json.loads(args.candidate_edge_config.read_text(encoding="utf-8"))
        candidate_edges = {
            int(loc): set(record.get("onramp_edges", [])) for loc, record in config.items()
        }
    locations = [item for item in report["locations"] if args.location is None or item["location_id"] == args.location]
    if args.location is not None and not locations:
        raise ValueError(f"location {args.location} absent from inventory")
    if len(locations) == 1:
        fig, only_axis = plt.subplots(figsize=(9, 8), dpi=180)
        axes = [only_axis]
    else:
        fig, grid = plt.subplots(2, 4, figsize=(20, 11), dpi=180)
        axes = list(grid.flat)
    for location, ax in zip(locations, axes):
        loc = location["location_id"]
        normal, internal, map_lanes = read_map(args.map_dir / f"exid_loc{loc}_orig.net.xml")
        for shape in normal:
            ax.plot(shape[:, 0], shape[:, 1], color="#d8dde2", linewidth=0.55, zorder=1)
        for shape in internal:
            ax.plot(shape[:, 0], shape[:, 1], color="#a6adb5", linewidth=0.35, linestyle="--", zorder=1)
        annotated_lanes = [
            item for item in location["start_lanes"]
            if candidate_edges is None or item["edge_id"] in candidate_edges[loc]
        ]
        maximum = max(item["track_count"] for item in annotated_lanes)
        colors = plt.get_cmap("tab20")(np.linspace(0, 0.95, len(annotated_lanes)))
        colors_by_lane = {item["lane_id"]: color for item, color in zip(annotated_lanes, colors)}
        handles = []
        for item in annotated_lanes:
            color = colors_by_lane[item["lane_id"]]
            shape = map_lanes.get(item["lane_id"])
            if shape is None:
                continue
            strength = 0.35 + 0.65 * item["track_count"] / maximum
            ax.plot(shape[:, 0], shape[:, 1], color=color, linewidth=2.0, alpha=strength, zorder=3)
            mid = shape[len(shape) // 2]
            text = item["lane_id"] if args.counts_in_legend else f"{item['lane_id']}\nn={item['track_count']}"
            ax.annotate(text, mid, xytext=(3, 3), textcoords="offset points",
                        fontsize=6.3, color="#5b2130", zorder=4,
                        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.8})
            handles.append(Line2D([0], [0], color=color, linewidth=2.4, label=f"{item['lane_id']}  (n={item['track_count']})"))
        if args.counts_in_legend:
            ax.legend(handles=handles, title="Start lane / count", loc="upper left", bbox_to_anchor=(1.01, 1.0),
                      fontsize=7, title_fontsize=8, framealpha=0.95, borderaxespad=0)
        ax.set_aspect("equal", adjustable="box")
        if candidate_edges is None:
            subtitle = f"{location['candidate_tracks']} candidates / {len(location['start_lanes'])} start lanes"
        else:
            kept = sum(item["track_count"] for item in annotated_lanes)
            subtitle = f"legacy-corridor start lanes: {kept}/{location['candidate_tracks']} tracks"
        ax.set_title(f"loc{loc}: {subtitle}", fontsize=9)
        ax.axis("off")
    for ax in axes[len(locations):]:
        ax.axis("off")
    title = "Candidate trajectory start lanes: colored = observed start lane (not a ramp label)"
    if candidate_edges is not None:
        title = "Start lanes inside the legacy candidate-ramp corridor only; select target ramps from this list"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.83 if args.counts_in_legend and len(locations) == 1 else 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(args.output)


if __name__ == "__main__":
    main()
