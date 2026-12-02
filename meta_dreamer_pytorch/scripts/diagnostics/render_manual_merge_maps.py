"""Render researcher-confirmed ramp starts and their SUMO merge corridors."""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def load_map(net_path: Path):
    root = ET.parse(net_path).getroot()
    normal, internal, by_lane, by_edge, internal_by_lane = [], [], {}, {}, {}
    for edge in root.findall("edge"):
        is_internal = edge.get("function") == "internal"
        for lane in edge.findall("lane"):
            raw = lane.get("shape", "").split()
            if len(raw) < 2:
                continue
            shape = np.asarray([[float(v) for v in item.split(",")[:2]] for item in raw])
            (internal if is_internal else normal).append(shape)
            if is_internal:
                internal_by_lane[lane.get("id", "")] = shape
            else:
                by_lane[lane.get("id", "")] = shape
                by_edge.setdefault(edge.get("id", ""), []).append(shape)
    successors, connection_vias = {}, {}
    for connection in root.findall("connection"):
        source, target = connection.get("from"), connection.get("to")
        if source and target:
            successors.setdefault(source, set()).add(target)
            via = connection.get("via")
            if via:
                connection_vias.setdefault((source, target), []).append(via)
    return normal, internal, by_lane, by_edge, internal_by_lane, successors, connection_vias


def path_to_main(start: str, group: dict, successors: dict[str, set[str]]) -> list[str]:
    """Shortest directed SUMO edge path from one start edge to this group's main road."""
    targets = set(group.get("main_roads", []))
    allowed = set(group["edges"]) | targets
    queue = [(start, [start])]
    visited = {start}
    while queue:
        edge, path = queue.pop(0)
        if edge in targets:
            return path
        for successor in successors.get(edge, set()):
            if successor in allowed and successor not in visited:
                visited.add(successor)
                queue.append((successor, path + [successor]))
    return []


def edge_anchor(shapes: list[np.ndarray]) -> tuple[float, float] | None:
    """A stable location for a compact edge-ID annotation."""
    if not shapes:
        return None
    shape = max(shapes, key=len)
    return tuple(shape[len(shape) // 2])


def draw_location(ax, loc: int, rules: dict, endpoints: dict, map_dir: Path, annotate: bool = False) -> None:
    normal, internal, by_lane, by_edge, internal_by_lane, successors, connection_vias = load_map(
        map_dir / f"exid_loc{loc}_orig.net.xml"
    )
    for shape in normal:
        ax.plot(shape[:, 0], shape[:, 1], color="#d6dce2", linewidth=0.55, zorder=1)
    for shape in internal:
        ax.plot(shape[:, 0], shape[:, 1], color="#9da7b0", linewidth=0.4, linestyle="--", zorder=1)
    start_lanes = set(rules["allowed_start_lanes"][str(loc)])
    start_edges = {lane.rsplit("_", 1)[0] for lane in start_lanes}
    route_ramp_edges, route_main_edges, endpoint_edges = set(), set(), set()
    # The `via` lane is the physical SUMO internal connector between two
    # normal edges. It is part of the merge continuation, not a gap in the map.
    route_connectors: dict[str, tuple[str, str]] = {}
    for start_edge in start_edges:
        for group in endpoints[str(loc)]["ramp_groups"]:
            if start_edge not in group["edges"]:
                continue
            path = path_to_main(start_edge, group, successors)
            if not path:
                continue
            route_ramp_edges.update(edge for edge in path if edge in set(group["edges"]))
            route_main_edges.update(edge for edge in path if edge in set(group.get("main_roads", [])))
            endpoint_edges.update(endpoint["edge"] for endpoint in group["merge_endpoints"] if endpoint["edge"] in path)
            for source, target in zip(path, path[1:]):
                for via in connection_vias.get((source, target), []):
                    route_connectors[via] = (source, target)
    # Orange is only the directed continuation for a selected start edge, not
    # every edge in an old multi-branch ramp group.
    ramp_only_edges = route_ramp_edges - start_edges
    for edge in ramp_only_edges:
        for shape in by_edge.get(edge, []):
            ax.plot(shape[:, 0], shape[:, 1], color="#ef9b32", linewidth=1.6, alpha=0.95, zorder=3)
    for edge in route_main_edges:
        for shape in by_edge.get(edge, []):
            ax.plot(shape[:, 0], shape[:, 1], color="#4daf4a", linewidth=1.5, alpha=0.9, zorder=3)
    for via in route_connectors:
        shape = internal_by_lane.get(via)
        if shape is not None:
            ax.plot(shape[:, 0], shape[:, 1], color="#ef9b32", linewidth=2.0, alpha=0.98, zorder=4)
    for group in endpoints[str(loc)]["ramp_groups"]:
        for endpoint in group["merge_endpoints"]:
            if endpoint["edge"] in endpoint_edges:
                ax.scatter(endpoint["x"], endpoint["y"], marker="^", s=32, c="#d73027", edgecolors="#7f0000", linewidths=0.4, zorder=5)
    for lane in start_lanes:
        shape = by_lane.get(lane)
        if shape is not None:
            ax.plot(shape[:, 0], shape[:, 1], color="#2171b5", linewidth=2.2, zorder=4)
    if annotate:
        # IDs make the semantic boundary auditable: e.g. loc4 -1#1 is
        # explicitly orange (ramp) and only its next edge can be green.
        labels = [(edge, "start", "#084a83") for edge in sorted(start_edges)]
        labels += [(edge, "ramp", "#a85c00") for edge in sorted(ramp_only_edges)]
        labels += [(edge, "main", "#287c2e") for edge in sorted(route_main_edges)]
        for edge, role, color in labels:
            anchor = edge_anchor(by_edge.get(edge, []))
            if anchor is None:
                continue
            ax.annotate(
                f"{edge} ({role})", xy=anchor, xytext=(3, 3),
                textcoords="offset points", fontsize=5.2, color=color,
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.82},
                zorder=6,
            )
        for via, (source, target) in sorted(route_connectors.items()):
            anchor = edge_anchor([internal_by_lane[via]]) if via in internal_by_lane else None
            if anchor is not None:
                ax.annotate(
                    f"{source}→{target}", xy=anchor, xytext=(3, -6),
                    textcoords="offset points", fontsize=4.6, color="#a85c00",
                    bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.8},
                    zorder=6,
                )
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"loc{loc}", fontsize=10)
    ax.axis("off")


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制人工确认起始 lane 的汇入地图")
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    endpoints = json.loads(args.endpoints.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for loc in range(7):
        fig, ax = plt.subplots(figsize=(8, 7), dpi=180)
        draw_location(ax, loc, rules, endpoints, args.map_dir, annotate=True)
        fig.legend(handles=[
            Line2D([0], [0], color="#2171b5", linewidth=2.5, label="confirmed start lane"),
            Line2D([0], [0], color="#ef9b32", linewidth=2.0, label="ramp continuation"),
            Line2D([0], [0], color="#ef9b32", linewidth=2.0, label="SUMO via connector"),
            Line2D([0], [0], color="#4daf4a", linewidth=2.0, label="first target main-road edge"),
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#d73027", markeredgecolor="#7f0000", label="map merge endpoint"),
        ], loc="upper right", fontsize=8, framealpha=0.95)
        fig.suptitle("Manual start-lane and merge-corridor map", fontsize=12)
        fig.tight_layout()
        fig.savefig(args.output_dir / f"loc{loc}_manual_merge_map_v2.png", bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=180)
    for loc, ax in enumerate(axes.flat[:7]):
        draw_location(ax, loc, rules, endpoints, args.map_dir)
    axes.flat[7].axis("off")
    fig.legend(handles=[
        Line2D([0], [0], color="#2171b5", linewidth=2.5, label="confirmed start lane"),
        Line2D([0], [0], color="#ef9b32", linewidth=2.0, label="ramp continuation"),
        Line2D([0], [0], color="#ef9b32", linewidth=2.0, label="SUMO via connector"),
        Line2D([0], [0], color="#4daf4a", linewidth=2.0, label="first target main-road edge"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#d73027", markeredgecolor="#7f0000", label="map merge endpoint"),
    ], loc="lower center", ncol=5, fontsize=8, framealpha=0.95)
    fig.suptitle("Manual-confirmed exiD ramp-to-main merge corridors", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(args.output_dir / "all_locations_manual_merge_map_v2.png", bbox_inches="tight")
    print(args.output_dir)


if __name__ == "__main__":
    main()
