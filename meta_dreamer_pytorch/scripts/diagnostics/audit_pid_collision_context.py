#!/usr/bin/env python3
"""Audit collision context for closed-loop reference-PID rollouts.

The raw exiD reference and MetaDrive scenario use different coordinate frames:
raw CSV -> SUMO-centred scenario -> ScenarioEnv SDC-centred runtime.  This
audit inverts both translations before comparing the actual PID terminal state
with nearby recorded traffic, avoiding a false nearest-neighbour conclusion.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]


def load_renderer():
    path = REPO_ROOT / "meta_dreamer_pytorch/scripts/diagnostics/render_validation_maps.py"
    spec = importlib.util.spec_from_file_location("exid_renderer", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def relative_geometry(point: np.ndarray, other: pd.Series, heading_deg: float, ego_length: float, ego_width: float) -> dict:
    heading = math.radians(heading_deg)
    hx, hy = math.cos(heading), math.sin(heading)
    dx, dy = float(other.xCenter - point[0]), float(other.yCenter - point[1])
    longitudinal = dx * hx + dy * hy
    lateral = -dx * hy + dy * hx
    return {
        "centre_distance_m": math.hypot(dx, dy),
        "longitudinal_m": longitudinal,
        "lateral_m": lateral,
        "longitudinal_edge_gap_m": abs(longitudinal) - (ego_length + float(other.length)) / 2.0,
        "lateral_envelope_limit_m": (ego_width + float(other.width)) / 2.0,
        "lateral_envelope_overlap": abs(lateral) <= (ego_width + float(other.width)) / 2.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain PID terminal collisions against raw exiD traffic")
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    renderer = load_renderer()
    rows = []
    for summary_path in sorted(args.rollout_dir.glob("*_pid_summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not summary.get("collision"):
            continue
        sample = summary["sample"]
        rollout_path = summary_path.with_name(summary_path.name.replace("_pid_summary.json", "_pid_rollout.npz"))
        with np.load(rollout_path, allow_pickle=False) as data:
            step = int(data["step"][-1])
            raw_frame = int(data["raw_frame"][-1])
            actual_runtime = np.asarray(data["position_m"][-1], dtype=np.float64)
            reference_runtime = np.asarray(data["reference_position_m"][-1], dtype=np.float64)
            speed = float(data["speed_mps"][-1])
            reference_speed = float(data["reference_speed_mps"][-1])
        loc, rec, ego_id = (int(sample[key]) for key in ("location_id", "recording_id", "track_id"))
        _, sumo_offset_x, sumo_offset_y = renderer.build_map_features(loc)
        runtime_offset = np.asarray(summary["reference_coordinate_offset_m"], dtype=np.float64)
        raw_offset = runtime_offset + np.asarray([sumo_offset_x, sumo_offset_y])
        actual_raw = actual_runtime - raw_offset
        reference_raw = reference_runtime - raw_offset
        tracks = pd.read_csv(args.data_dir / f"{rec:02d}_tracks.csv", low_memory=False)
        frame = tracks[tracks.frame == raw_frame]
        ego = frame[frame.trackId == ego_id].iloc[0]
        others = frame[frame.trackId != ego_id].copy()
        others["centre_distance_to_pid"] = np.hypot(others.xCenter - actual_raw[0], others.yCenter - actual_raw[1])
        partner = others.nsmallest(1, "centre_distance_to_pid").iloc[0]
        actual_geom = relative_geometry(actual_raw, partner, float(ego.heading), float(ego.length), float(ego.width))
        reference_geom = relative_geometry(reference_raw, partner, float(ego.heading), float(ego.length), float(ego.width))
        rows.append({
            "sample_id": sample["sample_id"], "location_id": loc, "recording_id": rec,
            "ego_track_id": ego_id, "collision_step": step, "raw_frame": raw_frame,
            "partner_track_id": int(partner.trackId), "partner_heading_deg": float(partner.heading),
            "ego_heading_deg": float(ego.heading), "actual_speed_mps": speed, "reference_speed_mps": reference_speed,
            "actual_minus_reference_m": float(np.linalg.norm(actual_raw - reference_raw)),
            "human_reference_partner_geometry": reference_geom,
            "pid_actual_partner_geometry": actual_geom,
            "interpretation": (
                "longitudinal PID lag placed ego inside an overlapping rear-vehicle gap"
                if actual_geom["lateral_envelope_overlap"] and actual_geom["longitudinal_edge_gap_m"] < 1.0
                else "nearest raw-traffic context needs manual review"
            ),
        })
    payload = {
        "schema_version": 1,
        "kind": "closed_loop_pid_collision_context_audit",
        "coordinate_transform": "raw_csv + SUMO map offset + ScenarioEnv runtime offset; audit inverts both offsets",
        "n_collisions": len(rows),
        "collisions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_collisions": len(rows), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
