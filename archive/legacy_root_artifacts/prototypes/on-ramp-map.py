#!/usr/bin/env python3
"""
MetaDrive + LE-WM joint simulation runner.

This script supports lane-keeping and on-ramp merge scenarios and runs online
rollouts. It can optionally dump RGB frames for quick sanity checks.
"""

import argparse
import os
from pathlib import Path
import random as _random

from typing import List, Optional

import h5py
import numpy as np

try:
    from metadrive import MetaDriveEnv
    from metadrive.component.navigation_module.node_network_navigation import (
        NodeNetworkNavigation,
    )
    from metadrive.component.pgblock.first_block import FirstPGBlock
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.constants import DEFAULT_AGENT
except ImportError as exc:
    raise SystemExit(
        "MetaDrive is not installed. Please run: pip install metadrive-simulator"
    ) from exc


def _build_lane_keep_env(image_size: int, use_render: bool, start_seed: int) -> MetaDriveEnv:
    config = dict(
        use_render=use_render,
        num_scenarios=1000,
        start_seed=start_seed,
        horizon=100000,
        # Keep map setting consistent with your previous implementation.
        map=30,
        traffic_density=0.1,
        random_traffic=True,
        random_spawn_lane_index=False,
        vehicle_config=dict(
            navigation_module=NodeNetworkNavigation,
            show_navi_mark=True,
            show_dest_mark=True,
            show_line_to_navi_mark=True,
            show_line_to_dest=True,
            show_lidar=False,
            enable_reverse=False,
            image_source="rgb_camera",
        ),
        agent_configs={
            DEFAULT_AGENT: dict(
                spawn_lane_index=(FirstPGBlock.NODE_1, FirstPGBlock.NODE_2, 0),
            )
        },
        sensors=dict(
            rgb_camera=(RGBCamera, image_size, image_size),
        ),
        image_observation=True,
        norm_pixel=False,
        stack_size=1,
        out_of_road_done=True,
        crash_vehicle_done=False,
        crash_object_done=False,
    )
    return MetaDriveEnv(config)


def _build_on_ramp_env(image_size: int, use_render: bool, start_seed: int) -> MetaDriveEnv:
    config = dict(
        use_render=use_render,
        num_scenarios=1000,
        start_seed=start_seed,
        horizon=100000,
        # Match historical on-ramp setup.
        map_config=dict(
            type="block_sequence",
            config="SSrSS",
            lane_num=3,
            lane_width=3.5,
        ),
        traffic_density=0.1,
        random_traffic=True,
        random_spawn_lane_index=False,
        vehicle_config=dict(
            navigation_module=NodeNetworkNavigation,
            show_navi_mark=True,
            show_dest_mark=True,
            show_line_to_navi_mark=True,
            show_line_to_dest=True,
            show_lidar=False,
            enable_reverse=False,
            image_source="rgb_camera",
            spawn_longitude=10.0,
            spawn_lateral=0.0,
        ),
        sensors=dict(
            rgb_camera=(RGBCamera, image_size, image_size),
        ),
        image_observation=True,
        norm_pixel=False,
        stack_size=1,
        out_of_road_done=True,
        crash_vehicle_done=False,
        crash_object_done=False,
    )
    return MetaDriveEnv(config)


def _extract_image(obs: dict, image_size: int) -> np.ndarray:
    img = obs.get("image")
    if img is None:
        return np.zeros((image_size, image_size, 3), dtype=np.uint8)
    if img.ndim == 4:
        img = img[..., -1]
    if img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
    return img


def _place_agent_on_ramp(env: MetaDriveEnv) -> None:
    """Place the agent onto a ramp lane to match historical setup."""
    try:
        from metadrive.utils.pg.utils import get_all_lanes

        roadnet = env.engine.current_map.road_network
        all_lanes = get_all_lanes(roadnet)
        ramp_lane = None
        for lane in all_lanes:
            try:
                if hasattr(lane, "speed_limit") and lane.speed_limit < 25:
                    ramp_lane = lane
                    break
            except Exception:
                continue
        if ramp_lane is None and all_lanes:
            ramp_lane = all_lanes[0]
        if ramp_lane is None:
            return

        agent = env.agent
        vcfg = getattr(agent, "config", {}) if hasattr(agent, "config") else {}
        spawn_longitude = float(vcfg.get("spawn_longitude", 10.0))
        spawn_lateral = float(vcfg.get("spawn_lateral", 0.0))
        new_position = ramp_lane.position(spawn_longitude, spawn_lateral)
        new_heading = ramp_lane.heading_theta_at(spawn_longitude)
        if hasattr(agent, "set_position"):
            agent.set_position(new_position, height=agent.HEIGHT / 2)
        if hasattr(agent, "set_heading_theta"):
            agent.set_heading_theta(new_heading)
        agent.spawn_place = new_position
        if hasattr(agent, "set_static"):
            agent.set_static(False)
    except Exception:
        pass


def _lane_keep_policy(env: MetaDriveEnv) -> np.ndarray:
    vehicle = env.agent
    steer = 0.0
    throttle = 0.2
    try:
        lane = vehicle.lane
        if lane is not None:
            _, lat = lane.local_coordinates(vehicle.position)
            steer = float(np.clip(-0.20 * lat, -1.0, 1.0))
        velocity = getattr(vehicle, "velocity", [0.0, 0.0, 0.0])
        speed = float(np.linalg.norm(np.asarray(velocity[:2], dtype=np.float32)))
        throttle = 0.45 if speed < 8.0 else 0.20
    except Exception:
        pass
    return np.array([steer, throttle], dtype=np.float32)


def _on_ramp_merge_policy(env: MetaDriveEnv) -> np.ndarray:
    """Navigate using MetaDrive navigation checkpoints + lane keeping.

    Uses nav.get_checkpoints() which returns (cp1, cp2) — the end of the
    current reference lane and the end of the next reference lane. Steers
    toward cp2 (merge target) for anticipatory merge control, plus
    immediate lane-based lateral/heading correction for stability.
    """
    vehicle = env.agent
    steer = 0.0
    throttle = 0.3
    try:
        pos = np.asarray(vehicle.position[:2], dtype=np.float64)
        heading = float(vehicle.heading_theta)
        velocity = getattr(vehicle, "velocity", [0.0, 0.0, 0.0])
        speed = float(np.linalg.norm(np.asarray(velocity[:2], dtype=np.float32)))

        # --- Navigation checkpoint steering ---
        nav = getattr(vehicle, "navigation", None)
        nav_steer = 0.0
        if nav is not None:
            try:
                cp1, cp2 = nav.get_checkpoints()
                cp1 = np.asarray(cp1[:2], dtype=np.float64)
                cp2 = np.asarray(cp2[:2], dtype=np.float64)
                dist_to_cp1 = np.linalg.norm(cp1 - pos)
                # When close to lane end → steer toward next lane end (merge!)
                # Otherwise → steer toward current lane end
                target = cp2 if dist_to_cp1 < 15.0 else cp1
                angle_to_target = np.arctan2(target[1] - pos[1], target[0] - pos[0])
                angle_diff = (angle_to_target - heading + np.pi) % (2 * np.pi) - np.pi
                nav_steer = float(np.clip(angle_diff * 1.5, -1.0, 1.0))
            except Exception:
                pass

        # --- Lane-based lateral + heading correction ---
        lane_steer = 0.0
        lane = vehicle.lane
        if lane is not None:
            try:
                lon, lat = lane.local_coordinates(vehicle.position)
                lane_steer = float(np.clip(-1.0 * lat, -1.0, 1.0))
                lane_heading = float(lane.heading_theta_at(lon))
                heading_error = (lane_heading - heading + np.pi) % (2 * np.pi) - np.pi
                lane_steer += float(np.clip(heading_error * 1.5, -0.8, 0.8))
            except Exception:
                pass

        # Combine: navigation for route + lane for stability
        steer = float(np.clip(0.5 * nav_steer + 0.5 * lane_steer, -1.0, 1.0))

        # --- Throttle: proportional speed control ---
        target_speed = 8.0
        speed_error = target_speed - speed
        if speed_error > 3.0:
            throttle = 0.5
        elif speed_error > 1.0:
            throttle = 0.35
        elif speed_error > 0:
            throttle = 0.2
        elif speed_error > -2.0:
            throttle = 0.05
        else:
            throttle = 0.0
    except Exception:
        pass
    return np.array([steer, throttle], dtype=np.float32)


def _extract_observation(obs: dict, env: MetaDriveEnv) -> np.ndarray:
    state = obs.get("state")
    if state is not None:
        arr = np.asarray(state, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            return arr
    vehicle = env.agent
    velocity = np.asarray(getattr(vehicle, "velocity", [0.0, 0.0, 0.0]), dtype=np.float32)
    angular_velocity = np.asarray(
        getattr(vehicle, "angular_velocity", [0.0, 0.0, 0.0]), dtype=np.float32
    )
    steering = np.asarray([getattr(vehicle, "steering", 0.0)], dtype=np.float32)
    throttle = np.asarray([getattr(vehicle, "throttle_brake_action", 0.0)], dtype=np.float32)
    return np.concatenate([velocity, angular_velocity, steering, throttle], axis=0)


def _random_policy(env: MetaDriveEnv, rng: np.random.RandomState) -> np.ndarray:
    """Random exploration policy with slight forward bias."""
    steer = rng.uniform(-0.3, 0.3)
    throttle = rng.uniform(0.1, 0.5)
    return np.array([steer, throttle], dtype=np.float32)


def _mixed_policy(env: MetaDriveEnv, rng: np.random.RandomState, rule_weight: float = 0.7) -> np.ndarray:
    """Mix rule-based and random actions for diverse data collection."""
    if rng.random() < rule_weight:
        return _on_ramp_merge_policy(env)
    return _random_policy(env, rng)


def _idm_action(env: MetaDriveEnv) -> np.ndarray:
    """Use MetaDrive's built-in IDMPolicy to follow navigation routing."""
    from metadrive.policy.idm_policy import IDMPolicy
    agent = env.agents[DEFAULT_AGENT]
    if not hasattr(agent, "_external_idm_policy"):
        agent._external_idm_policy = IDMPolicy(
            control_object=agent,
            random_seed=0,
        )
    action = agent._external_idm_policy.act()
    return np.asarray(action, dtype=np.float32)


def _write_h5(
    h5_path: Path,
    episodes_pixels: List[np.ndarray],
    episodes_actions: List[np.ndarray],
    episodes_obs: List[np.ndarray],
    episodes_rewards: Optional[List[np.ndarray]] = None,
    episodes_terminals: Optional[List[np.ndarray]] = None,
) -> None:
    ep_len = np.asarray([len(x) for x in episodes_actions], dtype=np.int64)
    if len(ep_len) == 0:
        raise RuntimeError("No episode data collected; cannot write dataset.")
    ep_offset = np.zeros_like(ep_len)
    if len(ep_len) > 1:
        ep_offset[1:] = np.cumsum(ep_len[:-1])

    pixels = np.concatenate(episodes_pixels, axis=0).astype(np.uint8)
    actions = np.concatenate(episodes_actions, axis=0).astype(np.float32)
    observations = np.concatenate(episodes_obs, axis=0).astype(np.float32)

    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("ep_len", data=ep_len, dtype=np.int64)
        f.create_dataset("ep_offset", data=ep_offset, dtype=np.int64)
        f.create_dataset("pixels", data=pixels, compression="gzip")
        f.create_dataset("action", data=actions, compression="gzip")
        f.create_dataset("observation", data=observations, compression="gzip")
        if episodes_rewards is not None:
            rewards = np.concatenate(episodes_rewards, axis=0).astype(np.float32)
            f.create_dataset("reward", data=rewards, compression="gzip")
        if episodes_terminals is not None:
            terminals = np.concatenate(episodes_terminals, axis=0).astype(np.float32)
            f.create_dataset("terminal", data=terminals, compression="gzip")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps-per-episode", type=int, default=1000)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--save-frames-dir", default="")
    parser.add_argument("--write-h5", action="store_true")
    parser.add_argument("--dataset-name", default="metadrive")
    parser.add_argument("--scenario", choices=["lane_keep", "on_ramp"], default="on_ramp")
    parser.add_argument("--policy", choices=["rule", "random", "mixed", "idm"], default="rule",
                        help="Data collection policy: rule=expert-style, random=exploration, mixed=both, idm=MetaDrive built-in IDM")
    parser.add_argument("--fixed-seed", type=int, default=42)
    parser.add_argument("--increment-seed", action="store_true")
    parser.add_argument("--cache-dir", default="")
    args = parser.parse_args()

    frames_dir = Path(args.save_frames_dir).expanduser() if args.save_frames_dir else None
    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)

    all_pixels = []
    all_actions = []
    all_observations = []
    all_rewards = []
    all_terminals = []

    if args.scenario == "on_ramp":
        env = _build_on_ramp_env(args.image_size, args.render, args.start_seed)
        rule_policy = _on_ramp_merge_policy
    else:
        env = _build_lane_keep_env(args.image_size, args.render, args.start_seed)
        rule_policy = _lane_keep_policy

    rng = np.random.RandomState(args.fixed_seed)
    # Also create a Python random for mixed policy
    _random.seed(args.fixed_seed)

    try:
        for ep in range(args.episodes):
            if args.increment_seed:
                reset_seed = args.start_seed + ep
            else:
                # Match previous behavior for on-ramp reproducibility.
                reset_seed = args.fixed_seed if args.scenario == "on_ramp" else args.start_seed + ep
            obs, _ = env.reset(seed=reset_seed)
            if args.scenario == "on_ramp":
                _place_agent_on_ramp(env)
            ep_reward = 0.0
            ep_pixels = []
            ep_actions = []
            ep_observations = []
            ep_rewards = []
            ep_terminals = []
            for step in range(args.steps_per_episode):
                # Select action based on policy type
                if args.policy == "random":
                    action = _random_policy(env, rng)
                elif args.policy == "mixed":
                    action = _mixed_policy(env, rng, rule_weight=0.7)
                elif args.policy == "idm":
                    action = _idm_action(env)
                else:  # "rule" (default)
                    action = rule_policy(env)

                obs, rew, terminated, truncated, info = env.step(action)
                ep_reward += float(rew)
                ep_pixels.append(_extract_image(obs, args.image_size))
                ep_actions.append(np.asarray(action, dtype=np.float32))
                ep_observations.append(_extract_observation(obs, env))
                ep_rewards.append(np.asarray(rew, dtype=np.float32))
                # Terminal flag: 1.0 if episode ends this step
                is_terminal = 1.0 if (terminated or truncated) else 0.0
                ep_terminals.append(np.asarray(is_terminal, dtype=np.float32))

                if frames_dir:
                    try:
                        from PIL import Image

                        img = ep_pixels[-1]
                        Image.fromarray(img).save(frames_dir / f"ep{ep:03d}_t{step:05d}.png")
                    except Exception:
                        pass
                if terminated or truncated:
                    break
            if ep_actions:
                all_pixels.append(np.stack(ep_pixels, axis=0))
                all_actions.append(np.stack(ep_actions, axis=0))
                all_observations.append(np.stack(ep_observations, axis=0))
                all_rewards.append(np.stack(ep_rewards, axis=0))
                all_terminals.append(np.stack(ep_terminals, axis=0))
            print(
                f"[joint-sim] episode={ep} seed={reset_seed} policy={args.policy} "
                f"steps={step + 1} reward={ep_reward:.2f} "
                f"arrive={info.get('arrive_dest', False)} out_of_road={info.get('out_of_road', False)}"
            )
    finally:
        env.close()

    if args.write_h5:
        cache_dir = (
            Path(args.cache_dir).expanduser()
            if args.cache_dir
            else Path(os.environ.get("STABLEWM_HOME", "~/.stable-wm")).expanduser()
        )
        h5_path = cache_dir / f"{args.dataset_name}.h5"
        _write_h5(h5_path, all_pixels, all_actions, all_observations,
                  episodes_rewards=all_rewards, episodes_terminals=all_terminals)
        print(
            f"[joint-sim] wrote dataset: {h5_path} "
            f"(episodes={len(all_actions)} steps={int(sum(len(x) for x in all_actions))})"
        )


if __name__ == "__main__":
    main()
