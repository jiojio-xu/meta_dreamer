"""基于经验可学习性的训练数据路由。"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable

import numpy as np

from .schema import EpisodeRecord


class Route(str, Enum):
    NEEDS_EVAL = "needs_eval"
    REPAIR = "repair"
    SFT = "sft"
    RL = "rl"
    MASTERED = "mastered"
    WM_UPDATE = "wm_update"


@dataclass(frozen=True)
class LearnabilityStats:
    scenario_id: str
    policy_success: float | None
    expert_success: float | None
    return_variance: float | None
    wm_uncertainty: float | None
    policy_episodes: int
    expert_episodes: int
    data_valid: bool

    @property
    def gap(self) -> float | None:
        if self.policy_success is None or self.expert_success is None:
            return None
        return self.expert_success - self.policy_success


@dataclass(frozen=True)
class RoutingThresholds:
    min_policy_episodes: int = 5
    min_expert_episodes: int = 1
    expert_repair_max: float = 0.5
    expert_sft_min: float = 0.8
    sft_policy_max: float = 0.05
    mastered_policy_min: float = 0.8
    min_return_variance: float = 0.01
    max_wm_uncertainty: float = 0.3


@dataclass(frozen=True)
class RoutingDecision:
    scenario_id: str
    route: Route
    reason: str
    stats: LearnabilityStats

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["route"] = self.route.value
        value["gap"] = self.stats.gap
        return value


def aggregate_learnability(records: Iterable[EpisodeRecord]) -> list[LearnabilityStats]:
    groups: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for record in records:
        groups[record.scenario_id].append(record)

    stats = []
    for scenario_id, items in sorted(groups.items()):
        policy = [item for item in items if item.controller == "policy"]
        expert = [item for item in items if item.controller == "expert"]
        wm_errors = [item.wm_error for item in policy if item.wm_error is not None]
        stats.append(LearnabilityStats(
            scenario_id=scenario_id,
            policy_success=float(np.mean([item.success for item in policy])) if policy else None,
            expert_success=float(np.mean([item.success for item in expert])) if expert else None,
            return_variance=float(np.var([item.return_value for item in policy])) if policy else None,
            wm_uncertainty=float(np.mean(wm_errors)) if wm_errors else None,
            policy_episodes=len(policy),
            expert_episodes=len(expert),
            data_valid=all(item.data_valid for item in items),
        ))
    return stats


def decide_route(stats: LearnabilityStats, thresholds: RoutingThresholds | None = None) -> RoutingDecision:
    t = thresholds or RoutingThresholds()
    if not stats.data_valid:
        return RoutingDecision(stats.scenario_id, Route.REPAIR, "数据或控制协议无效", stats)
    if (stats.policy_episodes < t.min_policy_episodes or
            stats.expert_episodes < t.min_expert_episodes):
        return RoutingDecision(stats.scenario_id, Route.NEEDS_EVAL, "rollout 次数不足", stats)
    if stats.policy_success is None or stats.expert_success is None or stats.wm_uncertainty is None:
        return RoutingDecision(stats.scenario_id, Route.NEEDS_EVAL, "缺少策略、专家或世界模型评估", stats)
    if stats.expert_success < t.expert_repair_max:
        return RoutingDecision(stats.scenario_id, Route.REPAIR, "专家上限过低，先修复数据或环境", stats)
    if stats.wm_uncertainty > t.max_wm_uncertainty:
        return RoutingDecision(stats.scenario_id, Route.WM_UPDATE, "世界模型不确定性过高", stats)
    if stats.policy_success >= t.mastered_policy_min:
        return RoutingDecision(stats.scenario_id, Route.MASTERED, "当前策略已稳定掌握", stats)
    if stats.policy_success <= t.sft_policy_max:
        if stats.expert_success >= t.expert_sft_min:
            return RoutingDecision(stats.scenario_id, Route.SFT, "策略不会但专家可解", stats)
        return RoutingDecision(stats.scenario_id, Route.NEEDS_EVAL, "专家上限不足以确认可恢复", stats)
    if (stats.return_variance or 0.0) >= t.min_return_variance:
        return RoutingDecision(stats.scenario_id, Route.RL, "部分掌握且存在可区分回报", stats)
    return RoutingDecision(stats.scenario_id, Route.SFT, "RL 信号不足，使用恢复轨迹监督", stats)


def append_episode(path: Path, record: EpisodeRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def load_episodes(path: Path) -> list[EpisodeRecord]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    records.append(EpisodeRecord.from_dict(json.loads(line)))
                except Exception as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return records
