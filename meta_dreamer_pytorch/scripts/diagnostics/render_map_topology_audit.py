"""Render a compact, connector-aware topology audit for all exiD maps.

Usage:
    python scripts/diagnostics/render_map_topology_audit.py \
      --map-dir ../mirro_data_map --audit outputs/data_audit/map_topology_audit_all_locations_v1.json \
      --output outputs/data_audit/map_topology_audit_all_locations_v1.png
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _lanes(net_path: Path):
    normal, internal, by_edge = [], [], {}
    root = ET.parse(net_path).getroot()
    for edge in root.findall("edge"):
        is_internal = edge.get("function") == "internal"
        shapes = []
        for lane in edge.findall("lane"):
            raw = lane.get("shape", "").split()
            if len(raw) < 2:
                continue
            shape = np.asarray([[float(v) for v in point.split(",")[:2]] for point in raw])
            (internal if is_internal else normal).append(shape)
            shapes.append(shape)
        if not is_internal:
            by_edge[edge.get("id", "")] = shapes
    return normal, internal, by_edge


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制全部 SUMO merge endpoint 拓扑审计图")
    parser.add_argument("--map-dir", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.audit.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=180)
    for ax, location in zip(axes.flat, report["locations"]):
        loc = location["location_id"]
        normal, internal, by_edge = _lanes(args.map_dir / f"exid_loc{loc}_orig.net.xml")
        for shape in normal:
            ax.plot(shape[:, 0], shape[:, 1], color="#d8dde2", linewidth=0.6, zorder=1)
        for shape in internal:
            ax.plot(shape[:, 0], shape[:, 1], color="#9aa0a6", linewidth=0.45,
                    linestyle="--", alpha=0.8, zorder=2)

        for group in location["ramp_groups"]:
            for edge_id in group["ramp_edges"]:
                for shape in by_edge.get(edge_id, []):
                    ax.plot(shape[:, 0], shape[:, 1], color="#c9821e", linewidth=1.4, zorder=3)
            endpoints = group["endpoints"]
            for endpoint in endpoints:
                xy = endpoint["xy"]
                ax.scatter(*xy, marker="^", s=42, color="#d7301f", edgecolors="#7f0000", linewidths=0.4, zorder=5)
            zone_centres = []
            for zone in range(group["physical_merge_zone_count"]):
                points = [e["xy"] for e in endpoints if e["physical_merge_zone_id"] == zone]
                zone_centres.append(np.mean(points, axis=0))
            for centre in zone_centres:
                ax.add_patch(plt.Circle(centre, 12, fill=False, color="#f39c12", linewidth=1.0, zorder=4))
            ax.text(0.02, 0.03 + 0.07 * group["group_index"],
                    f"G{group['group_index']}: {group['raw_endpoint_count']} raw → {group['physical_merge_zone_count']} zone",
                    transform=ax.transAxes, fontsize=7, color="#424242", va="bottom")

        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"loc{loc} | internal {location['referenced_internal_lane_count']}/{location['internal_lane_count']}", fontsize=9)
        ax.axis("off")
    axes.flat[-1].axis("off")
    fig.suptitle(
        "LEGACY SUMO connector consistency only: amber=unverified candidate edge, "
        "dashed gray=internal connector. This is NOT an on-ramp semantic map.", fontsize=11,
    )
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(args.output)


if __name__ == "__main__":
    main()
