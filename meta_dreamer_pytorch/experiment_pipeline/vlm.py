"""VLM 失败诊断输出协议；VLM 不参与真值判定。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .routing import Route


ALLOWED_FAILURES = {
    "gap_selection",
    "late_merge_recovery",
    "speed_control",
    "lane_tracking",
    "collision_avoidance",
    "map_or_data_error",
    "unknown",
}
ALLOWED_ROUTES = {Route.REPAIR, Route.SFT, Route.RL, Route.WM_UPDATE}


@dataclass(frozen=True)
class VLMDiagnosis:
    failure_type: str
    missing_skill: str
    recoverable: bool
    recommended_route: Route
    confidence: float

    @classmethod
    def parse(cls, value: str | dict[str, Any]) -> "VLMDiagnosis":
        data = json.loads(value) if isinstance(value, str) else dict(value)
        required = {"failure_type", "missing_skill", "recoverable", "recommended_route", "confidence"}
        if set(data) != required:
            raise ValueError(f"VLM JSON 字段必须恰好为 {sorted(required)}")
        route = Route(str(data["recommended_route"]).lower())
        confidence = float(data["confidence"])
        if data["failure_type"] not in ALLOWED_FAILURES:
            raise ValueError("failure_type 不在允许集合")
        if route not in ALLOWED_ROUTES:
            raise ValueError("recommended_route 不能是 mastered 或 needs_eval")
        if not isinstance(data["recoverable"], bool) or not 0.0 <= confidence <= 1.0:
            raise ValueError("recoverable 或 confidence 无效")
        if not isinstance(data["missing_skill"], str) or not data["missing_skill"].strip():
            raise ValueError("missing_skill 不能为空")
        return cls(
            failure_type=data["failure_type"],
            missing_skill=data["missing_skill"].strip(),
            recoverable=data["recoverable"],
            recommended_route=route,
            confidence=confidence,
        )


def diagnosis_prompt(context: dict[str, Any]) -> str:
    schema = {
        "failure_type": sorted(ALLOWED_FAILURES),
        "missing_skill": "简短技能名",
        "recoverable": True,
        "recommended_route": sorted(route.value for route in ALLOWED_ROUTES),
        "confidence": 0.0,
    }
    return (
        "你只做驾驶失败诊断，不修改仿真真值、成功标签或奖励。"
        "仅输出一个 JSON 对象，不要解释。\n"
        f"输出约束：{json.dumps(schema, ensure_ascii=False)}\n"
        f"样本信息：{json.dumps(context, ensure_ascii=False)}"
    )
