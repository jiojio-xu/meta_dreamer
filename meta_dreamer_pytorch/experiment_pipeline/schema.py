"""跨数据生成、训练和评测共用的最小协议。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping


class Outcome(str, Enum):
    MERGE_SUCCESS = "merge_success"
    COLLISION = "collision"
    OUT_OF_ROAD = "out_of_road"
    TIMEOUT = "timeout"


def classify_outcome(
    *,
    merge_success: bool = False,
    collision: bool = False,
    out_of_road: bool = False,
    timeout: bool = False,
) -> Outcome:
    """返回互斥终止事件；标记缺失或冲突时立即报错。"""
    flags = {
        Outcome.MERGE_SUCCESS: merge_success,
        Outcome.COLLISION: collision,
        Outcome.OUT_OF_ROAD: out_of_road,
        Outcome.TIMEOUT: timeout,
    }
    selected = [outcome for outcome, enabled in flags.items() if enabled]
    if len(selected) != 1:
        raise ValueError(f"终止事件必须且只能有一个，当前为 {[x.value for x in selected]}")
    return selected[0]


@dataclass(frozen=True)
class EpisodeRecord:
    scenario_id: str
    controller: str
    outcome: Outcome
    return_value: float
    steps: int
    seed: int
    wm_error: float | None = None
    data_valid: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scenario_id:
            raise ValueError("scenario_id 不能为空")
        if self.controller not in {"policy", "expert"}:
            raise ValueError("controller 必须是 policy 或 expert")
        if self.steps < 0:
            raise ValueError("steps 不能为负数")

    @property
    def success(self) -> bool:
        return self.outcome is Outcome.MERGE_SUCCESS

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["outcome"] = self.outcome.value
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EpisodeRecord":
        data = dict(value)
        data["outcome"] = Outcome(data["outcome"])
        return cls(**data)
