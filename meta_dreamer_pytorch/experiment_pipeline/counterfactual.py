"""控制对齐 sidecar 与反事实候选数据工具。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


@dataclass(frozen=True)
class RolloutResult:
    next_latent: np.ndarray
    collision_horizon: int
    out_of_road_horizon: int
    progress: float
    return_value: float


def generate_action_candidates(
    base_actions: np.ndarray,
    *,
    expert_actions: np.ndarray | None = None,
    steer_offsets: Iterable[float] = (-0.15, 0.0, 0.15),
    throttle_offsets: Iterable[float] = (-0.2, 0.0, 0.2),
) -> np.ndarray:
    """围绕策略动作生成固定短视域候选，并去除重复序列。"""
    base = np.asarray(base_actions, dtype=np.float32)
    if base.ndim != 2 or base.shape[1] != 2:
        raise ValueError("base_actions 必须为 (H, 2)")
    candidates = [base]
    if expert_actions is not None:
        expert = np.asarray(expert_actions, dtype=np.float32)
        if expert.shape != base.shape:
            raise ValueError("expert_actions 必须与 base_actions 同形")
        candidates.append(expert)
    for steer in steer_offsets:
        for throttle in throttle_offsets:
            candidate = base + np.asarray([steer, throttle], dtype=np.float32)
            candidates.append(np.clip(candidate, -1.0, 1.0))

    unique: list[np.ndarray] = []
    for candidate in candidates:
        if not any(np.allclose(candidate, old, atol=1e-6) for old in unique):
            unique.append(candidate)
    return np.stack(unique)


def collect_candidates(
    candidate_actions: np.ndarray,
    rollout: Callable[[np.ndarray], RolloutResult],
) -> dict[str, np.ndarray]:
    """真实 rollout 由调用方提供，确保每个候选都从同一状态重置。"""
    actions = np.asarray(candidate_actions, dtype=np.float32)
    if actions.ndim != 3 or actions.shape[-1] != 2:
        raise ValueError("candidate_actions 必须为 (K, H, 2)")
    results = [rollout(sequence) for sequence in actions]
    return {
        "candidate_actions": actions,
        "real_next_latents": np.stack([item.next_latent for item in results]).astype(np.float32),
        "collision_horizon": np.asarray([item.collision_horizon for item in results], dtype=np.int16),
        "out_of_road_horizon": np.asarray([item.out_of_road_horizon for item in results], dtype=np.int16),
        "progress": np.asarray([item.progress for item in results], dtype=np.float32),
        "returns": np.asarray([item.return_value for item in results], dtype=np.float32),
    }


def collect_gym_candidates(
    candidate_actions: np.ndarray,
    *,
    reset_to_state: Callable[[], tuple[Any, Any]],
    encode_observation: Callable[[Any], np.ndarray],
    progress_from_info: Callable[[dict[str, Any]], float],
) -> dict[str, np.ndarray]:
    """用 Gym 风格环境执行真实分支；reset_to_state 每次必须返回同一状态。"""
    def rollout(sequence: np.ndarray) -> RolloutResult:
        env, observation = reset_to_state()
        total_return = 0.0
        collision_horizon = -1
        out_of_road_horizon = -1
        info: dict[str, Any] = {}
        try:
            for step, action in enumerate(sequence, 1):
                transition = env.step(action)
                if len(transition) == 5:
                    observation, reward, terminated, truncated, info = transition
                    done = bool(terminated or truncated)
                else:
                    observation, reward, done, info = transition
                total_return += float(reward)
                if collision_horizon < 0 and any(info.get(key, False) for key in ("collision", "crash", "crash_vehicle")):
                    collision_horizon = step
                if out_of_road_horizon < 0 and info.get("out_of_road", False):
                    out_of_road_horizon = step
                if done:
                    break
            return RolloutResult(
                next_latent=np.asarray(encode_observation(observation), dtype=np.float32),
                collision_horizon=collision_horizon,
                out_of_road_horizon=out_of_road_horizon,
                progress=float(progress_from_info(info)),
                return_value=total_return,
            )
        finally:
            close = getattr(env, "close", None)
            if close is not None:
                close()

    return collect_candidates(candidate_actions, rollout)


def save_counterfactual_sample(
    output: Path,
    *,
    state_id: str,
    current_latent: np.ndarray,
    candidate_actions: np.ndarray,
    real_next_latents: np.ndarray,
    collision_horizon: np.ndarray,
    out_of_road_horizon: np.ndarray,
    progress: np.ndarray,
    returns: np.ndarray,
) -> None:
    current = np.asarray(current_latent, dtype=np.float32)
    actions = np.asarray(candidate_actions, dtype=np.float32)
    futures = np.asarray(real_next_latents, dtype=np.float32)
    if current.ndim != 1 or actions.ndim != 3 or actions.shape[-1] != 2:
        raise ValueError("current_latent 或 candidate_actions 形状错误")
    candidate_count = actions.shape[0]
    arrays = {
        "real_next_latents": futures,
        "collision_horizon": np.asarray(collision_horizon, dtype=np.int16),
        "out_of_road_horizon": np.asarray(out_of_road_horizon, dtype=np.int16),
        "progress": np.asarray(progress, dtype=np.float32),
        "returns": np.asarray(returns, dtype=np.float32),
    }
    if futures.shape != (candidate_count, current.shape[0]):
        raise ValueError("real_next_latents 必须为 (K, feature_dim)")
    if any(value.shape != (candidate_count,) for key, value in arrays.items() if key != "real_next_latents"):
        raise ValueError("候选标签必须全部为 (K,)")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        schema_version=np.asarray(1, dtype=np.int16),
        state_id=np.asarray(state_id),
        current_latent=current,
        candidate_actions=actions,
        **arrays,
    )


def write_control_sidecar(
    output: Path,
    *,
    applied_actions: np.ndarray,
    action_valid: np.ndarray,
    tracking_error: np.ndarray,
    collision: np.ndarray,
    out_of_road: np.ndarray,
    merge_success: np.ndarray,
    frame_ids: np.ndarray,
    timestamps: np.ndarray,
) -> None:
    arrays = {
        "applied_actions": np.asarray(applied_actions, dtype=np.float32),
        "action_valid": np.asarray(action_valid, dtype=bool),
        "tracking_error": np.asarray(tracking_error, dtype=np.float32),
        "collision": np.asarray(collision, dtype=bool),
        "out_of_road": np.asarray(out_of_road, dtype=bool),
        "merge_success": np.asarray(merge_success, dtype=bool),
        "frame_ids": np.asarray(frame_ids, dtype=np.int64),
        "timestamps": np.asarray(timestamps, dtype=np.float64),
    }
    frame_count = arrays["applied_actions"].shape[0]
    if arrays["applied_actions"].shape != (frame_count, 2):
        raise ValueError("applied_actions 必须为 (T, 2)")
    for key, value in arrays.items():
        expected = (frame_count, 2) if key == "applied_actions" else (frame_count,)
        if value.shape != expected:
            raise ValueError(f"control_v2 字段 {key} 必须为 {expected}")
    events = np.stack([arrays["collision"], arrays["out_of_road"], arrays["merge_success"]])
    if np.any(events.sum(axis=0) > 1):
        raise ValueError("collision、out_of_road 和 merge_success 必须互斥")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, schema_version=np.asarray(2, dtype=np.int16), **arrays)
