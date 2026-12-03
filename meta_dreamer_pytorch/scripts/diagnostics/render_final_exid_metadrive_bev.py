"""Render real MetaDrive off-screen BEV screenshots for all final exiD locations.

One verified, medium-local-density on-ramp vehicle is selected per location.
Each location is rendered in an independent process invocation by the calling
shell.  Within an invocation the environment is always closed in ``finally``;
this avoids Panda3D/SUMO map state leaking between locations.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("METADRIVE_HEADLESS", "1")

import cv2
import numpy as np


def load_renderer(repo_root: Path):
    path = repo_root / "meta_dreamer_pytorch/scripts/diagnostics/render_validation_maps.py"
    spec = importlib.util.spec_from_file_location("exid_renderer", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def choose_sample(selection: dict, loc: int, sample_id: str | None = None) -> dict:
    rows = [x for group in selection["selections"].values() for x in group if int(x["location_id"]) == loc]
    if sample_id is not None:
        exact = [x for x in rows if x["sample_id"] == sample_id]
        if len(exact) != 1:
            raise RuntimeError(f"loc{loc}: expected exactly one sample_id={sample_id}, got {len(exact)}")
        return exact[0]
    middle = [x for x in rows if x.get("density_bin_within_location") == "Mid"]
    pool = middle or rows
    completed = [x for x in pool if x.get("mainline_stable_frame") is not None]
    if not completed:
        raise RuntimeError(f"loc{loc}: no verified-completion sample in selection")
    return sorted(completed, key=lambda x: x["sample_id"])[0]


def capture_location(item: dict, renderer, data_dir: Path, output_dir: Path, camera_height: float, extra_raw_frames: list[int]) -> dict:
    """Replay raw exiD trajectory in MetaDrive and save three real camera frames."""
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.envs.scenario_env import ScenarioOnlineEnv
    from metadrive.policy.replay_policy import ReplayEgoCarPolicy
    from metadrive.scenario.scenario_description import ScenarioDescription

    loc, rec, track = int(item["location_id"]), int(item["recording_id"]), int(item["track_id"])
    features, off_x, off_y = renderer.build_map_features(loc)
    scenario_dict, length = renderer.build_scenario_dict(rec, track, loc, features, off_x, off_y, str(data_dir), max_vehicles=160)
    scenario = ScenarioDescription(scenario_dict)
    raw_start = int(scenario_dict["metadata"]["frame_range"][0])
    events = {
        "start": raw_start,
        "corridor_entry": int(item["merge_zone_entry_frame"]),
        "mainline_stable": int(item["mainline_stable_frame"]),
    }
    events.update({f"audit_raw{frame}": int(frame) for frame in extra_raw_frames})
    targets = {name: max(0, min(length - 1, raw_frame - raw_start)) for name, raw_frame in events.items()}
    env = ScenarioOnlineEnv(config=dict(
        use_render=False,
        image_observation=True,
        agent_policy=ReplayEgoCarPolicy,
        horizon=length + 50,
        store_map=False,
        set_static=True,
        camera_smooth=False,
        vehicle_config=dict(no_wheel_friction=True, show_navi_mark=False, image_source="rgb_camera"),
        sensors={"rgb_camera": (RGBCamera, 800, 600)},
        norm_pixel=False,
        height_scale=0.01,
    ))
    files = {}
    try:
        env.set_scenario(scenario)
        env.reset()
        ego = env.agent
        cam = env.engine.sensors["rgb_camera"]
        origin = env.engine.origin
        targets_by_step = {step: name for name, step in targets.items()}
        for step in range(length):
            env.step([0.0, 0.0])
            if ego is not None:
                pos = ego.position
                ego.set_position([float(pos[0]), float(pos[1])], height=float(ego.HEIGHT) / 2)
            if step not in targets_by_step:
                continue
            name = targets_by_step[step]
            pos = ego.position
            hpr = ego.origin.getHpr()
            image = cam.perceive(
                to_float=False, new_parent_node=origin,
                position=(float(pos[0]), float(pos[1]), camera_height),
                hpr=(hpr.getX(), -89.0, 0.0),
            )
            if image is None or image.ndim != 3:
                raise RuntimeError(f"loc{loc}: no RGB image at {name}")
            h, w = image.shape[:2]
            side = min(h, w)
            image = image[(h-side)//2:(h+side)//2, (w-side)//2:(w+side)//2]
            dst = output_dir / f"loc{loc}_rec{rec:02d}_track{track}_{name}_raw{events[name]}_step{step}.png"
            cv2.imwrite(str(dst), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            files[name] = dst.name
        missing = sorted(set(events) - set(files))
        if missing:
            raise RuntimeError(f"loc{loc}: missing captures {missing}")
    finally:
        # Mandatory: one map/engine lifetime per location.  Do not reuse the
        # engine for another SUMO topology.
        env.close()
    return {
        "location_id": loc, "recording_id": rec, "track_id": track,
        "sample_id": item["sample_id"], "start_lane_id": item["start_lane_id"],
        "density_bin_within_location": item["density_bin_within_location"],
        "raw_start_frame": raw_start, "event_raw_frames": events,
        "event_replay_steps": targets, "map_feature_count": len(features),
        "camera_height_m": camera_height, "files": files,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--location", type=int, required=True)
    p.add_argument("--sample-id", help="optional exact sample ID; otherwise use the deterministic mid-density representative")
    p.add_argument("--extra-raw-frame", type=int, action="append", default=[],
                   help="add an explicitly audited raw frame to the saved screenshots")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--camera-height-m", type=float, default=100.0)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    renderer = load_renderer(args.repo_root)
    item = choose_sample(json.loads(args.selection.read_text(encoding="utf-8")), args.location, args.sample_id)
    result = capture_location(item, renderer, args.data_dir, args.output_dir, args.camera_height_m, args.extra_raw_frame)
    (args.output_dir / f"loc{args.location}_render_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
