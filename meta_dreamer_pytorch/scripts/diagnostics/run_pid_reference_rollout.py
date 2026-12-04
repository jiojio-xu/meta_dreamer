#!/usr/bin/env python3
"""Run one real, closed-loop exiD reference-trajectory PID diagnostic.

This is deliberately *not* a learned policy and it is not a replay result.
The vehicle is controlled by a steering/speed PID in MetaDrive physics while
all other selected scenario vehicles follow their recorded trajectories.  It
answers a narrow but necessary question before model training: can the map,
initial state, action convention and vehicle settings reproduce the short
human reference trajectory without immediately leaving the drivable surface?

Run exactly one sample per process.  This prevents Panda3D/SUMO map state
from leaking between different exiD locations.  The batch launcher should
therefore invoke this file repeatedly rather than looping environments in one
Python process.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("METADRIVE_HEADLESS", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


_REFERENCE: dict[str, np.ndarray | float] = {}


def configure_reference(positions: np.ndarray, speeds: np.ndarray, dt: float,
                        progress_speed_gain: float = 0.0, progress_speed_cap: float = 0.0,
                        perturb_start_step: int | None = None, perturb_duration_steps: int = 0,
                        perturb_steer_delta: float = 0.0, perturb_throttle_delta: float = 0.0) -> None:
    """Set a process-local reference consumed by :class:`ReferencePIDPolicy`."""
    global _REFERENCE
    _REFERENCE = {
        "positions": np.asarray(positions, dtype=np.float64),
        "speeds": np.asarray(speeds, dtype=np.float64),
        "dt": float(dt),
        "progress_speed_gain": float(progress_speed_gain),
        "progress_speed_cap": float(progress_speed_cap),
        "perturb_start_step": perturb_start_step,
        "perturb_duration_steps": int(perturb_duration_steps),
        "perturb_steer_delta": float(perturb_steer_delta),
        "perturb_throttle_delta": float(perturb_throttle_delta),
    }


def load_renderer() -> object:
    path = REPO_ROOT / "meta_dreamer_pytorch/scripts/diagnostics/render_validation_maps.py"
    spec = importlib.util.spec_from_file_location("exid_renderer", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def select_sample(selection: dict, sample_id: str) -> dict:
    hits = [row for rows in selection["selections"].values() for row in rows if row["sample_id"] == sample_id]
    if len(hits) != 1:
        raise ValueError(f"Expected one sample_id={sample_id!r}, found {len(hits)}")
    return hits[0]


def capture_bev(env, height_m: float = 80.0) -> np.ndarray | None:
    """Return one real off-screen top-down RGB frame, or ``None`` on failure."""
    ego = env.agent
    camera = env.engine.sensors.get("rgb_camera")
    if ego is None or camera is None:
        return None
    pos = ego.position
    hpr = ego.origin.getHpr()
    image = camera.perceive(
        to_float=False,
        new_parent_node=env.engine.origin,
        position=(float(pos[0]), float(pos[1]), height_m),
        hpr=(hpr.getX(), -89.0, 0.0),
    )
    if image is None or image.ndim != 3:
        return None
    h, w = image.shape[:2]
    side = min(h, w)
    image = image[(h - side) // 2:(h + side) // 2, (w - side) // 2:(w + side) // 2]
    return image


def save_bev(env, destination: Path, height_m: float = 80.0) -> bool:
    """Save a real off-screen top-down frame; return False when sensor fails."""
    import cv2

    image = capture_bev(env, height_m)
    if image is None:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(destination), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)))


def resize_bev(image: np.ndarray, side_px: int) -> np.ndarray:
    """Resize an RGB BEV frame for the compact visual-dynamics cache."""
    import cv2

    if side_px <= 0:
        raise ValueError("sequence image size must be positive")
    return cv2.resize(image, (side_px, side_px), interpolation=cv2.INTER_AREA)


def run(item: dict, data_dir: Path, out_dir: Path, lookahead_m: float, max_steps: int | None,
        speed_kp: float, speed_ki: float, speed_kd: float, capture_images: bool,
        video_path: Path | None, video_fps: float, video_stride: int,
        progress_speed_gain: float, progress_speed_cap: float,
        sequence_dir: Path | None, sequence_image_size: int, sequence_stride: int,
        perturb_anchor: str, perturb_duration_steps: int,
        perturb_steer_delta: float, perturb_throttle_delta: float, capture_safety: bool = False,
        capture_contacts: bool = False) -> dict:
    # Import after PYTHONPATH is established so this file can be run both from
    # the repository and an offline git bundle clone on the GPU server.
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.envs.scenario_env import ScenarioOnlineEnv
    from metadrive.policy.base_policy import BasePolicy
    from metadrive.scenario.scenario_description import ScenarioDescription
    from metadrive.component.vehicle.base_vehicle import BaseVehicle
    from metadrive.policy.replay_policy import ReplayTrafficParticipantPolicy
    from meta_dreamer_pytorch.experiment_pipeline.live_ttc import nearest_conflicts

    last_action = np.zeros(2, dtype=np.float32)
    last_progress_error = 0.0
    last_target_speed = 0.0
    last_perturbation_active = False

    class ReferencePIDPolicy(BasePolicy):
        """Geometric pure-pursuit steering plus GT-speed PID.

        The reference is only an expert/control-chain diagnostic.  It is kept
        in a local class to avoid being imported by learned-policy training.
        """
        _KP, _KI, _KD = speed_kp, speed_ki, speed_kd

        def __init__(self, control_object, random_seed=None):
            super().__init__(control_object=control_object, random_seed=random_seed)
            self.step = 0
            self.integral = 0.0
            self.prev_error = 0.0

        def act(self, agent_id=None):
            nonlocal last_action, last_progress_error, last_target_speed, last_perturbation_active
            del agent_id
            positions = _REFERENCE["positions"]
            speeds = _REFERENCE["speeds"]
            dt = float(_REFERENCE["dt"])
            index = min(self.step, len(positions) - 1)
            ego_xy = np.asarray(self.control_object.position[:2], dtype=np.float64)

            # Search forward from the synchronized reference index for a point
            # far enough ahead to make steering stable at motorway speed.
            target = positions[index]
            for future in range(index + 1, len(positions)):
                target = positions[future]
                if float(np.linalg.norm(target - ego_xy)) >= lookahead_m:
                    break
            desired_heading = math.atan2(float(target[1] - ego_xy[1]), float(target[0] - ego_xy[0]))
            heading_error = wrap_angle(desired_heading - float(self.control_object.heading_theta))
            steer = float(np.clip(0.80 * heading_error, -1.0, 1.0))

            tangent_index = min(index + 1, len(positions) - 1)
            tangent = positions[tangent_index] - positions[max(index - 1, 0)]
            tangent_norm = float(np.linalg.norm(tangent))
            tangent = tangent / tangent_norm if tangent_norm > 1e-6 else np.array([math.cos(desired_heading), math.sin(desired_heading)])
            # Positive progress error means that physics ego is behind the
            # time-synchronised exiD reference.  This optional outer loop is
            # deliberately bounded; it is a calibration probe, not a learned
            # policy or a replacement for collision-aware longitudinal control.
            last_progress_error = float(np.dot(positions[index] - ego_xy, tangent))
            progress_speed = float(np.clip(
                float(_REFERENCE["progress_speed_gain"]) * last_progress_error,
                -float(_REFERENCE["progress_speed_cap"]), float(_REFERENCE["progress_speed_cap"]),
            ))
            desired_speed = float(speeds[index]) + progress_speed
            last_target_speed = desired_speed
            speed_error = desired_speed - float(self.control_object.speed)
            self.integral = float(np.clip(self.integral + speed_error * dt, -3.0, 3.0))
            derivative = (speed_error - self.prev_error) / dt
            self.prev_error = speed_error
            throttle = float(np.clip(self._KP * speed_error + self._KI * self.integral + self._KD * derivative, -1.0, 1.0))
            perturb_start = _REFERENCE["perturb_start_step"]
            last_perturbation_active = bool(
                perturb_start is not None and int(perturb_start) <= index < int(perturb_start) + int(_REFERENCE["perturb_duration_steps"])
            )
            if last_perturbation_active:
                steer = float(np.clip(steer + float(_REFERENCE["perturb_steer_delta"]), -1.0, 1.0))
                throttle = float(np.clip(throttle + float(_REFERENCE["perturb_throttle_delta"]), -1.0, 1.0))
            self.step += 1
            last_action = np.asarray([steer, throttle], dtype=np.float32)
            return last_action

    renderer = load_renderer()
    loc, rec, track = (int(item[key]) for key in ("location_id", "recording_id", "track_id"))
    features, off_x, off_y = renderer.build_map_features(loc)
    scenario_dict, t_len = renderer.build_scenario_dict(
        rec, track, loc, features, off_x, off_y, str(data_dir), max_vehicles=160
    )
    ego_track = scenario_dict["tracks"][str(track)]["state"]
    valid = np.asarray(ego_track["valid"], dtype=bool)
    positions = np.asarray(ego_track["position"], dtype=np.float64)[:, :2]
    velocities = np.asarray(ego_track["velocity"], dtype=np.float64)
    speeds = np.linalg.norm(velocities, axis=1)
    if not valid.all():
        raise RuntimeError("Ego track has gaps; a continuous reference is required for PID diagnostic")

    raw_start = int(scenario_dict["metadata"]["frame_range"][0])
    target_stable_step = max(0, int(item["mainline_stable_frame"]) - raw_start)
    anchor_frames = {
        "none": None,
        "corridor_entry": item.get("merge_zone_entry_frame"),
        "mainline_cross": item.get("mainline_cross_frame"),
    }
    if perturb_anchor not in anchor_frames:
        raise ValueError(f"Unknown perturb anchor: {perturb_anchor}")
    anchor_frame = anchor_frames[perturb_anchor]
    perturb_start_step = None if anchor_frame is None else max(0, int(anchor_frame) - raw_start)
    horizon = min(t_len, max_steps) if max_steps else t_len
    scenario = ScenarioDescription(scenario_dict)
    vehicle_config = dict(no_wheel_friction=False, show_navi_mark=False)
    capture_media = capture_images or video_path is not None or sequence_dir is not None
    if capture_media:
        vehicle_config["image_source"] = "rgb_camera"
    env = ScenarioOnlineEnv(config=dict(
        use_render=False,
        image_observation=capture_media,
        agent_policy=ReferencePIDPolicy,
        horizon=horizon + 1,
        store_map=False,
        set_static=True,
        camera_smooth=False,
        decision_repeat=2,  # 2 * 0.02 s = exiD's 25 Hz
        vehicle_config=vehicle_config,
        sensors={"rgb_camera": (RGBCamera, 800, 600)} if capture_media else {},
        norm_pixel=False,
        height_scale=0.01,
    ))
    # These are DefaultVehicle constructor parameters rather than keys in the
    # ScenarioEnv default vehicle_config.  Add them only after MetaDrive has
    # validated its base configuration (same pattern as train_online_dreamer_v2).
    env.config["vehicle_config"].update(
        {"max_engine_force": 3000.0, "max_brake_force": 600.0, "max_speed_km_h": 130.0},
        allow_add_new_key=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    captured: dict[str, str] = {}
    sequence_images: list[np.ndarray] = []
    sequence_actions: list[np.ndarray] = []
    sequence_raw_frames: list[int] = []
    video_writer = None
    video_frames = 0
    reference_offset = np.zeros(2, dtype=np.float64)
    end_reason = "reference_exhausted"
    contact_events = []
    contact_step = -1
    callback_handle = None
    try:
        env.set_scenario(scenario)
        env.reset()
        ego = env.agent
        if capture_contacts:
            from panda3d.core import PythonCallbackObject
            from metadrive.constants import MetaDriveType
            from metadrive.engine.core.collision_callback import collision_callback
            from metadrive.utils.utils import get_object_from_node

            def record_contact(contact, source):
                nodes = (contact.getNode0(), contact.getNode1())
                for i in range(2):
                    if nodes[i] != ego.chassis.node():
                        continue
                    other_node = nodes[1-i]
                    node_name = other_node.getName()
                    if node_name not in (MetaDriveType.VEHICLE, MetaDriveType.BUILDING, MetaDriveType.INVISIBLE_WALL,
                                         MetaDriveType.CYCLIST, MetaDriveType.PEDESTRIAN) and not MetaDriveType.is_traffic_object(node_name):
                        continue
                    try:
                        other = get_object_from_node(other_node)
                        name = getattr(other, 'name', None)
                        manager = env.engine.traffic_manager
                        scenario_id = manager._obj_id_to_scenario_id.get(name)
                        replay_velocity = None
                        replay_step = None
                        if name is not None and env.engine.has_policy(name, ReplayTrafficParticipantPolicy):
                            policy = env.engine.get_policy(name)
                            replay_step = int(policy.episode_step)
                            if replay_step < len(policy.traj_info) and policy.traj_info[replay_step] is not None:
                                replay_velocity = [float(v) for v in policy.traj_info[replay_step]['velocity'][:2]]
                        event = {'step': contact_step, 'source': source, 'node_type': other_node.getName(),
                                 'object_name': str(name) if name is not None else None,
                                 'scenario_id': str(scenario_id) if scenario_id is not None else None,
                                 'object_class': type(other).__name__ if other is not None else None,
                                 'ego_position_m': [float(v) for v in ego.position[:2]],
                                 'ego_velocity_mps': [float(v) for v in ego.velocity[:2]],
                                 'ego_heading_rad': float(ego.heading_theta),
                                 'other_position_m': [float(v) for v in other.position[:2]] if other is not None and hasattr(other, 'position') else None,
                                 'other_heading_rad': float(other.heading_theta) if other is not None and hasattr(other, 'heading_theta') else None,
                                 'other_dimensions_m': [float(other.LENGTH), float(other.WIDTH)] if other is not None and hasattr(other, 'LENGTH') and hasattr(other, 'WIDTH') else None,
                                 'other_replay_step': replay_step, 'other_replay_velocity_mps': replay_velocity}
                        contact_events.append(event)
                    except Exception as exc:
                        contact_events.append({'step': contact_step, 'capture_error': repr(exc)})

            def audited_callback(contact):
                # Preserve MetaDrive's original flags and collision behavior.
                collision_callback(contact)
                record_contact(contact, 'contact_added_callback')

            original_state_check = ego._state_check

            def audited_state_check():
                result = original_state_check()
                # MetaDrive also detects persistent contacts by querying both
                # worlds. Query at this same point before managers move actors.
                for world in (env.engine.physics_world.static_world, env.engine.physics_world.dynamic_world):
                    for contact in world.contactTest(ego.chassis.node(), True).getContacts():
                        record_contact(contact, 'state_check_contact_test')
                return result

            ego._state_check = audited_state_check
            callback_handle = PythonCallbackObject(audited_callback)
            env.engine.physics_world.dynamic_world.setContactAddedCallback(callback_handle)
        # Bullet may initialize a vehicle below z=0 for a scenario map.  Keep
        # this correction identical to the verified replay renderer.
        position = ego.position
        ego.set_position([float(position[0]), float(position[1])], height=float(ego.HEIGHT) / 2.0)
        # ScenarioEnv recentres a scenario around the SDC during reset.  The
        # raw CSV positions therefore need the same translation before they
        # are supplied to the controller or used for tracking-error reports.
        # The older PID diagnostic compared centred simulation coordinates with
        # uncentred CSV coordinates, which produced a meaningless ~200 m error.
        reference_offset = np.asarray(ego.position[:2], dtype=np.float64) - positions[0]
        positions = positions + reference_offset
        configure_reference(positions, speeds, dt=1.0 / 25.0,
                            progress_speed_gain=progress_speed_gain,
                            progress_speed_cap=progress_speed_cap,
                            perturb_start_step=perturb_start_step,
                            perturb_duration_steps=perturb_duration_steps,
                            perturb_steer_delta=perturb_steer_delta,
                            perturb_throttle_delta=perturb_throttle_delta)
        for step in range(horizon):
            contact_step = step
            observation, reward, terminated, truncated, info = env.step([0.0, 0.0])
            del observation
            position = np.asarray(ego.position[:2], dtype=np.float64)
            ref = positions[min(step, len(positions) - 1)]
            records.append({
                "step": step,
                "raw_frame": raw_start + step,
                "position_error_m": float(np.linalg.norm(position - ref)),
                "position_m": position.tolist(),
                "reference_position_m": ref.tolist(),
                "speed_mps": float(ego.speed),
                "reference_speed_mps": float(speeds[min(step, len(speeds) - 1)]),
                "pid_target_speed_mps": last_target_speed,
                "progress_error_m": last_progress_error,
                "on_lane": bool(getattr(ego, "on_lane", False)),
                "action": last_action.tolist(),
                "collision": bool(info.get("crash", False) or info.get("crash_vehicle", False)),
                "collision_flags": {key: bool(info.get(key, False)) for key in ('crash', 'crash_vehicle', 'crash_object', 'crash_human', 'crash_building', 'crash_sidewalk')},
                "out_of_road": bool(info.get("out_of_road", False) and not getattr(ego, "on_lane", False)),
                "environment_reward": float(reward),
                "perturbation_active": last_perturbation_active,
            })
            if capture_safety:
                # Replay actors are static bodies whose Bullet velocity can be
                # zero; read velocity from the replay policy at its actual
                # episode index, while positions/headings come from the live
                # spawned objects after manager updates.
                manager = env.engine.traffic_manager
                objects = []
                for object_id, other in manager.spawned_objects.items():
                    if not isinstance(other, BaseVehicle) or not env.engine.has_policy(object_id, ReplayTrafficParticipantPolicy):
                        continue
                    policy = env.engine.get_policy(object_id)
                    index = int(policy.episode_step)
                    if index >= len(policy.traj_info) or policy.traj_info[index] is None:
                        continue
                    replay = policy.traj_info[index]
                    objects.append({'id': int(manager._obj_id_to_scenario_id[object_id]),
                                    'position': np.asarray(other.position[:2], dtype=float),
                                    'velocity': np.asarray(replay['velocity'][:2], dtype=float),
                                    'heading': float(other.heading_theta), 'length': float(other.LENGTH), 'width': float(other.WIDTH)})
                ego_state = {'position': position, 'velocity': np.asarray(ego.velocity[:2], dtype=float),
                             'heading': float(ego.heading_theta), 'length': float(ego.LENGTH), 'width': float(ego.WIDTH)}
                conflicts = nearest_conflicts(ego_state, objects)
                nearby = sorted(objects, key=lambda obj: float(np.linalg.norm(obj['position'] - position)))[:12]
                snapshot = np.full((12, 8), np.nan, dtype=np.float32)
                for j, obj in enumerate(nearby):
                    snapshot[j] = [obj['id'], *obj['position'], *obj['velocity'], obj['heading'], obj['length'], obj['width']]
                records[-1].update({'ego_velocity': ego_state['velocity'], 'ego_heading': ego_state['heading'],
                                    'ego_dimensions': [ego_state['length'], ego_state['width']], 'nearby': snapshot,
                                    'traffic_count': len(objects), 'any_overlap': conflicts['overlap'],
                                    'min_ttc': conflicts['min_ttc'], 'min_ttc_id': conflicts['min_ttc_id'],
                                    'swept_ttc': conflicts['swept_ttc'], 'swept_id': conflicts['swept_id']})
                for role in ('front', 'rear'):
                    candidate = conflicts[role]
                    records[-1][f'{role}_ttc'] = candidate['ttc'] if candidate else np.nan
                    records[-1][f'{role}_gap'] = candidate['gap'] if candidate else np.nan
                    records[-1][f'{role}_closing'] = candidate['closing_speed'] if candidate else np.nan
                    records[-1][f'{role}_id'] = candidate['id'] if candidate else -1
            if sequence_dir is not None and step % sequence_stride == 0:
                image = capture_bev(env)
                if image is not None:
                    sequence_images.append(resize_bev(image, sequence_image_size))
                    sequence_actions.append(last_action.copy())
                    sequence_raw_frames.append(raw_start + step)
            if video_path is not None and step % video_stride == 0:
                import cv2

                image = capture_bev(env)
                if image is not None:
                    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    is_counterfactual = perturb_anchor != "none" and perturb_duration_steps > 0
                    panel_height = 88 if is_counterfactual else 64
                    cv2.rectangle(bgr, (8, 8), (700, panel_height), (0, 0, 0), thickness=-1)
                    cv2.putText(bgr, f"loc{loc}  {item['sample_id']}  step {step}", (18, 31),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(bgr, "Closed-loop reference PID diagnostic (not learned policy)", (18, 54),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 220, 255), 1, cv2.LINE_AA)
                    if is_counterfactual:
                        pulse = (
                            f"Counterfactual pulse: {perturb_anchor}; "
                            f"steer {perturb_steer_delta:+.2f}, throttle {perturb_throttle_delta:+.2f}; "
                            f"{perturb_duration_steps} steps"
                        )
                        cv2.putText(bgr, pulse, (18, 77), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.38, (100, 225, 255), 1, cv2.LINE_AA)
                    if video_writer is None:
                        video_path.parent.mkdir(parents=True, exist_ok=True)
                        video_writer = cv2.VideoWriter(
                            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), video_fps,
                            (int(bgr.shape[1]), int(bgr.shape[0])),
                        )
                        if not video_writer.isOpened():
                            raise RuntimeError(f"Cannot open video writer: {video_path}")
                    video_writer.write(bgr)
                    video_frames += 1
            if capture_images and step == 0:
                name = "start"
                path = out_dir / f"{item['sample_id']}_{name}.png"
                if save_bev(env, path):
                    captured[name] = path.name
            if capture_images and step == target_stable_step:
                name = "reference_stable_entry"
                path = out_dir / f"{item['sample_id']}_{name}.png"
                if save_bev(env, path):
                    captured[name] = path.name
            collision = records[-1]["collision"]
            out_of_road = records[-1]["out_of_road"]
            if collision:
                end_reason = "collision"
                break
            if out_of_road:
                end_reason = "out_of_road"
                break
            # Scenario navigation can signal route completion while the car is
            # still on a drivable lane during a lane change.  This is not a
            # physical terminal event; retain the rollout as the existing
            # online collector does, and stop only if it also leaves the road.
            if terminated and not getattr(ego, "on_lane", False):
                end_reason = "env_terminated"
                break
            if truncated:
                end_reason = "truncated"
                break
        if capture_images and records:
            path = out_dir / f"{item['sample_id']}_end.png"
            if save_bev(env, path):
                captured["end"] = path.name
    finally:
        # This script must remain one sample/process; this close is nevertheless
        # mandatory for a failed trajectory before its process exits.
        env.close()
        if video_writer is not None:
            video_writer.release()

    arrays = {
        key: np.asarray([row[key] for row in records])
        for key in ("step", "raw_frame", "position_error_m", "speed_mps", "reference_speed_mps", "pid_target_speed_mps", "progress_error_m", "on_lane", "collision", "out_of_road", "environment_reward", "perturbation_active")
    }
    arrays["position_m"] = np.asarray([row["position_m"] for row in records], dtype=np.float32)
    arrays["reference_position_m"] = np.asarray([row["reference_position_m"] for row in records], dtype=np.float32)
    arrays["action"] = np.asarray([row["action"] for row in records], dtype=np.float32)
    if capture_safety:
        # The simulation step is recorded after env.step; reference raw_frame
        # is its previous reference index. Replay traffic was audited against
        # raw_frame + 1 (the final step may have no active replay traffic).
        arrays['safety_traffic_raw_frame'] = arrays['raw_frame'] + 1
        for key in ('ego_velocity', 'ego_heading', 'ego_dimensions', 'nearby', 'traffic_count', 'any_overlap', 'min_ttc', 'min_ttc_id', 'swept_ttc', 'swept_id',
                    'front_ttc', 'front_gap', 'front_closing', 'front_id', 'rear_ttc', 'rear_gap', 'rear_closing', 'rear_id'):
            arrays[f'safety_{key}'] = np.asarray([row[key] for row in records])
    np.savez_compressed(out_dir / f"{item['sample_id']}_pid_rollout.npz", **arrays)
    sequence_output = None
    if sequence_dir is not None:
        if not sequence_images:
            raise RuntimeError("Compact sequence export requested but the camera produced no BEV frames")
        sequence_dir.mkdir(parents=True, exist_ok=True)
        sequence_output = sequence_dir / f"{item['sample_id']}_closed_loop_sequence.npz"
        dones = np.zeros(len(sequence_images), dtype=bool)
        if end_reason in {"collision", "out_of_road", "env_terminated", "truncated"}:
            dones[-1] = True
        # ``rewards`` is deliberately zeroed: environment reward has not yet
        # been reconciled with the final TTC/progress/terminal reward contract.
        # The actual raw value is retained separately for future audit, not
        # silently used as an offline supervisory target.
        np.savez_compressed(
            sequence_output,
            bev_images=np.asarray(sequence_images, dtype=np.uint8),
            actions=np.asarray(sequence_actions, dtype=np.float32),
            rewards=np.zeros(len(sequence_images), dtype=np.float32),
            dones=dones,
            frame=np.asarray(sequence_raw_frames, dtype=np.int32),
            environment_reward=np.asarray([
                records[min(i * sequence_stride, len(records) - 1)]["environment_reward"]
                for i in range(len(sequence_images))
            ], dtype=np.float32),
            location_id=np.asarray(loc, dtype=np.int32),
            recording_id=np.asarray(rec, dtype=np.int32),
            track_id=np.asarray(track, dtype=np.int32),
            sequence_stride_steps=np.asarray(sequence_stride, dtype=np.int32),
            reward_status=np.asarray("unlabeled_do_not_train_reward_head"),
        )
    reached_reference_entry = bool(records and records[-1]["step"] >= target_stable_step and end_reason not in {"collision", "out_of_road"})
    summary = {
        "schema_version": 1,
        "kind": "closed_loop_reference_trajectory_pid_diagnostic",
        "not_true_merge_success": "Reference stable-entry reach is a controller/map contract diagnostic; online semantic success needs a separate map-relative detector.",
        "sample": item,
        "raw_start_frame": raw_start,
        "target_reference_stable_step": target_stable_step,
        "lookahead_m": lookahead_m,
        "speed_pid_gains": {"kp": speed_kp, "ki": speed_ki, "kd": speed_kd},
        "progress_speed_feedback": {"gain_mps_per_m": progress_speed_gain, "cap_mps": progress_speed_cap},
        "counterfactual_perturbation": {
            "anchor": perturb_anchor, "start_step": perturb_start_step,
            "duration_steps": perturb_duration_steps, "steer_delta": perturb_steer_delta,
            "throttle_delta": perturb_throttle_delta,
        },
        "capture_images": capture_images,
        "compact_sequence": None if sequence_output is None else {
            "path": str(sequence_output), "image_size_px": sequence_image_size,
            "stride_steps": sequence_stride, "frames": len(sequence_images),
            "reward_status": "unlabeled_do_not_train_reward_head",
        },
        "video": None if video_path is None else {
            "path": str(video_path), "fps": video_fps, "stride": video_stride,
            "frames": video_frames, "duration_s": video_frames / video_fps if video_fps > 0 else None,
        },
        "reference_coordinate_offset_m": reference_offset.tolist(),
        "steps": len(records),
        "end_reason": end_reason,
        "reached_reference_stable_entry": reached_reference_entry,
        "collision": any(row["collision"] for row in records),
        "collision_flags_last_step": records[-1]['collision_flags'] if records else {},
        "contact_capture_enabled": capture_contacts,
        "contact_events": contact_events if capture_contacts else None,
        "out_of_road": any(row["out_of_road"] for row in records),
        "mean_position_error_m": float(np.mean(arrays["position_error_m"])) if records else None,
        "p95_position_error_m": float(np.quantile(arrays["position_error_m"], 0.95)) if records else None,
        "mean_speed_error_mps": float(np.mean(np.abs(arrays["speed_mps"] - arrays["reference_speed_mps"]))) if records else None,
        "captured": captured,
    }
    (out_dir / f"{item['sample_id']}_pid_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="One-process closed-loop exiD reference PID diagnostic")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lookahead-m", type=float, default=8.0)
    parser.add_argument("--max-steps", type=int, help="optional short canary horizon")
    parser.add_argument("--speed-kp", type=float, default=0.45)
    parser.add_argument("--speed-ki", type=float, default=0.10)
    parser.add_argument("--speed-kd", type=float, default=0.05)
    parser.add_argument("--progress-speed-gain", type=float, default=0.0,
                        help="bounded target-speed correction (m/s per metre) from signed path-progress error")
    parser.add_argument("--progress-speed-cap", type=float, default=2.0,
                        help="absolute cap (m/s) for the optional path-progress speed correction")
    parser.add_argument("--capture-images", action="store_true",
                        help="Save start/stable-entry/end BEV frames; keep off for bulk runs.")
    parser.add_argument("--video-path", type=Path,
                        help="Optional MP4 path. Implies camera capture; intended for manual review only.")
    parser.add_argument("--video-fps", type=float, default=12.5)
    parser.add_argument("--video-stride", type=int, default=2,
                        help="Write every N simulation steps; default preserves 25 Hz wall time at 12.5 fps.")
    parser.add_argument("--export-sequence-dir", type=Path,
                        help="Write a compact, action-aligned RGB sequence NPZ for visual-dynamics smoke tests.")
    parser.add_argument("--sequence-image-size", type=int, default=160)
    parser.add_argument("--sequence-stride", type=int, default=2,
                        help="Capture every N simulation steps; 2 gives 12.5 Hz from exiD's 25 Hz source.")
    parser.add_argument("--perturb-anchor", choices=("none", "corridor_entry", "mainline_cross"), default="none",
                        help="Optional time-free map-phase anchor for a bounded counterfactual action pulse.")
    parser.add_argument("--perturb-duration-steps", type=int, default=25)
    parser.add_argument("--perturb-steer-delta", type=float, default=0.0)
    parser.add_argument("--perturb-throttle-delta", type=float, default=0.0)
    parser.add_argument("--capture-safety", action="store_true", help="Record synchronized simulator ego and replay-traffic safety state")
    parser.add_argument("--capture-contacts", action="store_true", help="Record Bullet contact callbacks involving the ego vehicle")
    args = parser.parse_args()
    if args.sequence_image_size <= 0 or args.sequence_stride <= 0:
        raise ValueError("sequence-image-size and sequence-stride must both be positive")
    if args.perturb_duration_steps < 0:
        raise ValueError("perturb-duration-steps cannot be negative")
    item = select_sample(json.loads(args.selection.read_text(encoding="utf-8")), args.sample_id)
    result = run(item, args.data_dir, args.output_dir, args.lookahead_m, args.max_steps,
                 args.speed_kp, args.speed_ki, args.speed_kd, args.capture_images,
                 args.video_path, args.video_fps, args.video_stride,
                 args.progress_speed_gain, args.progress_speed_cap,
                 args.export_sequence_dir, args.sequence_image_size, args.sequence_stride,
                 args.perturb_anchor, args.perturb_duration_steps,
                 args.perturb_steer_delta, args.perturb_throttle_delta, args.capture_safety, args.capture_contacts)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
