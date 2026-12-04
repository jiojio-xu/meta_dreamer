#!/usr/bin/env python3
"""Evaluate PID rollout positions with Lanelet2 geometry, not reference time."""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np


def utm32_xy(lon: float, lat: float) -> tuple[float, float]:
    a, ecc_sq, k0 = 6378137.0, 0.00669438, 0.9996
    ecc_prime_sq = ecc_sq / (1.0 - ecc_sq)
    lat_rad, lon_rad, origin_rad = map(math.radians, (lat, lon, 9.0))
    n = a / math.sqrt(1.0 - ecc_sq * math.sin(lat_rad) ** 2)
    t, c = math.tan(lat_rad) ** 2, ecc_prime_sq * math.cos(lat_rad) ** 2
    aa = math.cos(lat_rad) * (lon_rad - origin_rad)
    m = a * ((1 - ecc_sq / 4 - 3 * ecc_sq**2 / 64 - 5 * ecc_sq**3 / 256) * lat_rad
             - (3 * ecc_sq / 8 + 3 * ecc_sq**2 / 32 + 45 * ecc_sq**3 / 1024) * math.sin(2 * lat_rad)
             + (15 * ecc_sq**2 / 256 + 45 * ecc_sq**3 / 1024) * math.sin(4 * lat_rad)
             - 35 * ecc_sq**3 / 3072 * math.sin(6 * lat_rad))
    return k0 * n * (aa + (1-t+c)*aa**3/6 + (5-18*t+t*t+72*c-58*ecc_prime_sq)*aa**5/120) + 500000, k0 * (m + n * math.tan(lat_rad) * (aa**2/2 + (5-t+9*c+4*c*c)*aa**4/24 + (61-58*t+t*t+600*c-330*ecc_prime_sq)*aa**6/720))


def inside(point: np.ndarray, polygon: np.ndarray) -> bool:
    x, y = point
    if x < polygon[:, 0].min() or x > polygon[:, 0].max() or y < polygon[:, 1].min() or y > polygon[:, 1].max():
        return False
    hit = False
    for current, previous in zip(polygon, np.roll(polygon, 1, axis=0)):
        if (current[1] > y) != (previous[1] > y):
            crossing = (previous[0] - current[0]) * (y-current[1]) / (previous[1]-current[1]) + current[0]
            if x < crossing:
                hit = not hit
    return hit


def polygons(osm: Path, net: Path) -> list[tuple[str, np.ndarray]]:
    root, net_root = ET.parse(osm).getroot(), ET.parse(net).getroot()
    location = net_root.find("location")
    offset = tuple(float(v) for v in location.get("netOffset").split(","))
    # MetaDrive's scenario renderer centres every map by its SUMO converted
    # boundary.  PID rollout coordinates live in that centred frame, so the
    # Lanelet polygons must receive the exact same transform.  Comparing them
    # in original SUMO coordinates silently made nearly every location
    # ``unknown`` (loc3 only appeared to work by coincidence).
    xmin, ymin, xmax, ymax = (float(v) for v in location.get("convBoundary").split(","))
    centre = np.asarray((-(xmax + xmin) / 2.0, -(ymax + ymin) / 2.0))
    nodes = {node.get("id"): (float(node.get("lon")), float(node.get("lat"))) for node in root.findall("node")}
    ways = {way.get("id"): [nd.get("ref") for nd in way.findall("nd")] for way in root.findall("way")}
    result = []
    for rel in root.findall("relation"):
        tags = {tag.get("k"): tag.get("v") for tag in rel.findall("tag")}
        if tags.get("type") != "lanelet":
            continue
        semantic = "ramp" if tags.get("onramp") == "yes" else "mainline" if tags.get("subtype") == "highway" else "corridor"
        bounds = {m.get("role"): m.get("ref") for m in rel.findall("member") if m.get("type") == "way" and m.get("role") in {"left", "right"}}
        if not bounds.get("left") or not bounds.get("right"):
            continue
        def project(refs):
            return np.asarray([
                (utm32_xy(*nodes[r])[0] + offset[0] + centre[0],
                 utm32_xy(*nodes[r])[1] + offset[1] + centre[1])
                for r in refs if r in nodes
            ])
        left, right = project(ways.get(bounds["left"], [])), project(ways.get(bounds["right"], []))
        if len(left) >= 2 and len(right) >= 2:
            result.append((semantic, np.vstack((left, right[::-1]))))
    return result


def classify(point: np.ndarray, shapes: list[tuple[str, np.ndarray]]) -> str:
    labels = {label for label, shape in shapes if inside(point, shape)}
    if labels == {"mainline"}:
        return "mainline"
    if labels == {"ramp"}:
        return "ramp"
    if labels:
        return "corridor"
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Map-semantic success evaluation for PID rollouts")
    parser.add_argument("--batch-summary", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--lanelet-dir", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--stable-mainline-steps", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    batch = json.loads(args.batch_summary.read_text(encoding="utf-8"))
    maps: dict[int, list[tuple[str, np.ndarray]]] = {}
    records = []
    for row in batch["rows"]:
        if row["status"] not in {"completed", "resumed"}:
            continue
        summary, item = row["summary"], row["item"]
        loc, sample_id = int(item["location_id"]), item["sample_id"]
        if loc not in maps:
            maps[loc] = polygons(args.lanelet_dir / f"location{loc}.osm", args.map_dir / f"exid_loc{loc}_orig.net.xml")
        with np.load(args.rollout_dir / f"{sample_id}_pid_rollout.npz", allow_pickle=False) as rollout:
            position = rollout["position_m"].astype(np.float64)
            collisions = rollout["collision"].astype(bool)
            out_of_roads = rollout["out_of_road"].astype(bool)
        raw_position = position - np.asarray(summary["reference_coordinate_offset_m"], dtype=np.float64)
        states = [classify(point, maps[loc]) for point in raw_position]
        streak = 0; first_mainline = None; success_step = None
        for step, state in enumerate(states):
            if state == "mainline":
                first_mainline = step if first_mainline is None else first_mainline
                streak += 1
                if streak >= args.stable_mainline_steps and success_step is None:
                    success_step = step
            else:
                streak = 0
        collision_steps = np.flatnonzero(collisions)
        out_steps = np.flatnonzero(out_of_roads)
        terminal_step = min(
            [int(step) for step in (collision_steps[:1].tolist() + out_steps[:1].tolist())],
            default=None,
        )
        # A confirmed success is terminal for the online task.  Events in a
        # diagnostic rollout *after* that instant must not retrospectively
        # negate it; actual online collection ends at this confirmation.
        if success_step is not None and (terminal_step is None or success_step < terminal_step):
            outcome = "semantic_success"
        elif collision_steps.size:
            outcome = "collision"
        elif out_steps.size:
            outcome = "out_of_road"
        else:
            outcome = "timeout_or_no_semantic_success"
        records.append({"sample_id": sample_id, "location_id": loc, "split": item["split"], "outcome": outcome,
                        "semantic_success": outcome == "semantic_success", "first_mainline_step": first_mainline,
                        "confirmed_success_step": success_step, "semantic_state_counts": dict(Counter(states)),
                        "first_terminal_step": terminal_step,
                        "reference_stable_entry_reached": bool(summary["reached_reference_stable_entry"])})
    payload = {"schema_version": 1, "kind": "lanelet_polygon_semantic_pid_evaluation", "stable_mainline_steps": args.stable_mainline_steps,
               "reference_time_independent": True,
               "coordinate_contract": "Lanelet UTM -> SUMO netOffset -> same convBoundary-centred frame used by MetaDrive ScenarioEnv",
               "summary": {"episodes": len(records), "outcomes": dict(Counter(r["outcome"] for r in records))}, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
