#!/usr/bin/env python3
"""Re-label geometric merge-zone entry and render auditable map overlays.

This script never edits legacy NPZ files.  It writes a sidecar whose new label
means *first entry to a fixed map merge zone*, not "true merge success".  The
latter additionally requires MetaDrive replay and a stable target-lane period.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PYTORCH_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PYTORCH_ROOT))
from experiment_pipeline.manifest import write_json_atomic


ROAD_COLORS = {
    "driving": "#d9d9d9", "stop": "#d9d9d9", "restricted": "#d9d9d9",
    "entry": "#bdd7ee", "onRamp": "#6baed6", "offRamp": "#9ecae1", "exit": "#9ecae1",
}


def scalar(data: np.lib.npyio.NpzFile, key: str, default: Any = None) -> Any:
    if key not in data:
        return default
    value = data[key]
    return value.item() if value.ndim == 0 else value


def endpoint_groups_for_location(config: dict[str, Any], location_id: int) -> list[dict[str, Any]]:
    groups = []
    for group in config[str(location_id)]["ramp_groups"]:
        endpoint_records = group["merge_endpoints"]
        endpoints = np.asarray(
            [(float(point["x"]), float(point["y"])) for point in endpoint_records], dtype=np.float64
        )
        if len(endpoints):
            groups.append({
                "edges": list(group["edges"]),
                "endpoints": endpoints,
                # A SUMO ramp group can contain two physical terminal branches.
                # Preserve the terminal edge so a trajectory receives one
                # concrete endpoint rather than an ambiguous group-level label.
                "endpoint_edges": [point.get("edge", "") for point in endpoint_records],
            })
    if not groups:
        raise ValueError(f"location {location_id} has no merge endpoint groups")
    return groups


def map_lanes(map_path: Path) -> tuple[list[tuple[np.ndarray, str]], dict[str, list[np.ndarray]]]:
    root = ET.parse(map_path).getroot()
    lanes: list[tuple[np.ndarray, str]] = []
    edges: dict[str, list[np.ndarray]] = defaultdict(list)
    for edge in root.findall("edge"):
        # SUMO represents every junction transition with an internal edge.  Keep
        # it in the background drawing (as a dashed line) so a valid `via`
        # connection is not visually mistaken for a broken road.  Do not add it
        # to `edges`: ramp-group matching must use only semantic road edges.
        is_internal = edge.get("function") == "internal"
        for lane in edge.findall("lane"):
            shape = lane.get("shape", "").split()
            if len(shape) < 2:
                continue
            points = np.asarray([[float(v) for v in point.split(",")[:2]] for point in shape])
            lane_type = "_sumo_internal" if is_internal else lane.get("type", "unknown")
            lanes.append((points, lane_type))
            if not is_internal:
                edges[edge.get("id", "")].append(points)
    return lanes, edges


def _distance_to_polylines(points: np.ndarray, polylines: list[np.ndarray]) -> np.ndarray:
    starts = np.concatenate([line[:-1] for line in polylines if len(line) >= 2])
    ends = np.concatenate([line[1:] for line in polylines if len(line) >= 2])
    vector = ends - starts
    denom = np.sum(vector * vector, axis=1)
    distances = []
    for point in points:
        rel = point - starts
        frac = np.clip(np.sum(rel * vector, axis=1) / denom, 0.0, 1.0)
        closest = starts + frac[:, None] * vector
        distances.append(float(np.sqrt(np.sum((point - closest) ** 2, axis=1)).min()))
    return np.asarray(distances)


def match_ramp_group(positions: np.ndarray, groups: list[dict[str, Any]], edge_shapes: dict[str, list[np.ndarray]]) -> int:
    """Choose the directed ramp group closest to the trajectory's early ramp segment."""
    prefix = positions[:max(20, min(len(positions), len(positions) // 3))]
    scores = []
    for group in groups:
        lines = [line for edge in group["edges"] for line in edge_shapes.get(edge, [])]
        scores.append(float(np.median(_distance_to_polylines(prefix, lines))) if lines else float("inf"))
    return int(np.argmin(scores))


def geometric_merge_label(positions: np.ndarray, endpoints: np.ndarray, radius_m: float) -> dict[str, Any]:
    distances = np.linalg.norm(positions[:, None, :] - endpoints[None, :, :], axis=2)
    nearest_endpoint = int(np.argmin(distances.min(axis=0)))
    per_frame = distances[:, nearest_endpoint]
    in_zone = np.flatnonzero(per_frame <= radius_m)
    return {
        "geometric_merge_zone_entry_idx": int(in_zone[0]) if len(in_zone) else -1,
        "nearest_merge_endpoint_index": nearest_endpoint,
        "nearest_merge_endpoint_xy": endpoints[nearest_endpoint].round(4).tolist(),
        "min_endpoint_distance_m": float(per_frame.min()),
        "endpoint_radius_m": radius_m,
    }


def draw_case(
    lanes: list[tuple[np.ndarray, str]],
    selected_endpoint: np.ndarray,
    other_endpoints: np.ndarray,
    positions: np.ndarray,
    legacy_idx: int,
    legacy_label: str,
    geometry_idx: int,
    title: str,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 8), dpi=150)
    for points, lane_type in lanes:
        is_internal = lane_type == "_sumo_internal"
        color = "#9aa0a6" if is_internal else ROAD_COLORS.get(lane_type, "#eeeeee")
        width = 0.7 if is_internal else (1.4 if lane_type in {"onRamp", "entry"} else 0.8)
        ax.plot(
            points[:, 0], points[:, 1], color=color, linewidth=width,
            linestyle="--" if is_internal else "-", alpha=0.9 if is_internal else 1.0, zorder=1,
        )

    x, y = positions[:, 0], positions[:, 1]
    ax.plot(x, y, color="#222222", linewidth=1.2, alpha=0.7, zorder=3, label="ego trajectory")
    # Sparse progressive dots make driving direction visible without obscuring the road.
    dot_idx = np.unique(np.linspace(0, len(positions) - 1, min(45, len(positions)), dtype=int))
    dots = ax.scatter(x[dot_idx], y[dot_idx], c=dot_idx, cmap="viridis", s=12, zorder=4, label="trajectory time")
    fig.colorbar(dots, ax=ax, shrink=0.74, label="sampled frame index")
    ax.scatter(x[0], y[0], s=65, marker="o", c="#2ca25f", edgecolors="white", linewidths=0.9,
               zorder=6, label="trajectory start")
    ax.scatter(x[-1], y[-1], s=65, marker="s", c="#756bb1", edgecolors="white", linewidths=0.9,
               zorder=6, label="trajectory end")
    if len(other_endpoints):
        ax.scatter(other_endpoints[:, 0], other_endpoints[:, 1], s=65, marker="^", c="#fcbba1",
                   edgecolors="#cb181d", linewidths=0.5, alpha=0.45, zorder=6, label="other ramp endpoint")
    ax.scatter(selected_endpoint[:, 0], selected_endpoint[:, 1], s=125, marker="^", c="#d7301f",
               edgecolors="darkred", linewidths=0.8, zorder=7, label="trajectory-matched ramp endpoint")
    if 0 <= legacy_idx < len(positions):
        ax.scatter(x[legacy_idx], y[legacy_idx], s=105, marker="X", c="#e31a1c", edgecolors="black",
                   linewidths=0.6, zorder=8, label=legacy_label)
    if 0 <= geometry_idx < len(positions):
        ax.scatter(x[geometry_idx], y[geometry_idx], s=125, marker="*", c="#ff9d00", edgecolors="black",
                   linewidths=0.6, zorder=9, label=f"geometric zone entry={geometry_idx}")

    focus = np.vstack((positions, selected_endpoint))
    pad = 45.0
    ax.set_xlim(float(focus[:, 0].min() - pad), float(focus[:, 0].max() + pad))
    ax.set_ylim(float(focus[:, 1].min() - pad), float(focus[:, 1].max() + pad))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.set_xlabel("X (m, SUMO / exiD coordinate)")
    ax.set_ylabel("Y (m, SUMO / exiD coordinate)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=7, framealpha=0.93)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def read_track(data_dir: Path, relative_path: str) -> dict[str, Any]:
    path = data_dir / relative_path
    with np.load(path, allow_pickle=False) as data:
        return {
            "path": relative_path,
            "location_id": int(scalar(data, "location_id")),
            "recording_id": int(scalar(data, "recording_id")),
            "track_id": int(scalar(data, "track_id")),
            "positions": np.asarray(data["positions"], dtype=np.float64),
            "legacy_merge_idx": int(scalar(data, "merge_frame_idx", -1)),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成几何 merge 标签 sidecar 与审计叠图")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--sample", required=True, type=Path, help="audit_sample_local_v1.json")
    parser.add_argument("--map-dir", required=True, type=Path)
    parser.add_argument("--endpoints", required=True, type=Path)
    parser.add_argument("--semantic-audit", required=True, type=Path,
                        help="audit_lanelet_merge_semantics.py 生成的报告")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--radius-m", type=float, default=25.0)
    args = parser.parse_args()

    sample = json.loads(args.sample.read_text(encoding="utf-8"))["tracks"]
    endpoint_config = json.loads(args.endpoints.read_text(encoding="utf-8"))
    semantic_records = {
        item["source_npz"]: item
        for item in json.loads(args.semantic_audit.read_text(encoding="utf-8"))["tracks"]
    }
    lanes_by_location: dict[int, list[tuple[np.ndarray, str]]] = {}
    edge_shapes_by_location: dict[int, dict[str, list[np.ndarray]]] = {}
    groups_by_location: dict[int, list[dict[str, Any]]] = {}
    labels: list[dict[str, Any]] = []
    counts: dict[int, int] = defaultdict(int)

    for entry in sample:
        track = read_track(args.data_dir, entry["source_npz"])
        location_id = track["location_id"]
        if location_id not in lanes_by_location:
            lanes, edges = map_lanes(args.map_dir / f"exid_loc{location_id}_orig.net.xml")
            lanes_by_location[location_id] = lanes
            edge_shapes_by_location[location_id] = edges
            groups_by_location[location_id] = endpoint_groups_for_location(endpoint_config, location_id)
        groups = groups_by_location[location_id]
        group_index = match_ramp_group(track["positions"], groups, edge_shapes_by_location[location_id])
        matched_endpoints = groups[group_index]["endpoints"]
        geometry = geometric_merge_label(track["positions"], matched_endpoints, args.radius_m)
        endpoint_index = geometry["nearest_merge_endpoint_index"]
        selected_endpoint = matched_endpoints[endpoint_index:endpoint_index + 1]
        # Display all non-selected endpoints as context, including a sibling
        # terminal branch in the same SUMO ramp group.
        group_siblings = np.delete(matched_endpoints, endpoint_index, axis=0)
        outside_group = [g["endpoints"] for i, g in enumerate(groups) if i != group_index]
        other_endpoints = np.concatenate([group_siblings, *outside_group]) \
            if len(group_siblings) or outside_group else np.empty((0, 2))
        record = {
            "schema_version": 1,
            "label_status": "geometric_merge_zone_candidate_not_true_merge_success",
            "source_npz": track["path"],
            "location_id": location_id,
            "recording_id": track["recording_id"],
            "track_id": track["track_id"],
            "legacy_merge_idx": track["legacy_merge_idx"],
            "legacy_lanelet_audit": semantic_records[track["path"]]["status"],
            "legacy_lanelet_audit_reason": semantic_records[track["path"]]["reason"],
            "matched_ramp_group_index": group_index,
            "matched_ramp_group_edges": groups[group_index]["edges"],
            "matched_endpoint_edge": groups[group_index]["endpoint_edges"][endpoint_index],
            **geometry,
        }
        labels.append(record)
        counts[location_id] += 1
        stem = Path(track["path"]).with_suffix("").as_posix().replace("/", "_")
        output = args.output_dir / "cases" / f"loc{location_id}" / f"{stem}.png"
        audit = semantic_records[track["path"]]
        legacy_label = (
            f"verified lanelet transition={track['legacy_merge_idx']}"
            if audit["status"] == "pass" else f"lanelet transition review={track['legacy_merge_idx']}"
        )
        draw_case(
            lanes_by_location[location_id], selected_endpoint, other_endpoints, track["positions"],
            track["legacy_merge_idx"], legacy_label, geometry["geometric_merge_zone_entry_idx"],
            f"loc{location_id} rec{track['recording_id']} track{track['track_id']} | ramp group {group_index}", output,
        )

    output_payload = {
        "schema_version": 1,
        "label_definition": "first entry within endpoint_radius_m of nearest fixed map merge endpoint",
        "not_a_label": "true merge success; requires MetaDrive replay with stable target-lane verification",
        "sample_source": str(args.sample.resolve()),
        "endpoint_source": str(args.endpoints.resolve()),
        "summary": {"tracks": len(labels), "locations": dict(sorted(counts.items()))},
        "tracks": labels,
    }
    write_json_atomic(output_payload, args.output_dir / "geometric_merge_labels_v1.json")
    print(f"labels={len(labels)} figures={args.output_dir / 'cases'}")


if __name__ == "__main__":
    main()
