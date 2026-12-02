#!/usr/bin/env python3
"""将 episode JSONL 聚合为可学习性统计和训练路由。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_pipeline.routing import (
    RoutingThresholds,
    aggregate_learnability,
    decide_route,
    load_episodes,
)
from experiment_pipeline.manifest import write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 SFT/RL/WM/修复/mastered 路由")
    parser.add_argument("--episodes", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wm-threshold", type=float, default=0.3)
    args = parser.parse_args()
    thresholds = RoutingThresholds(max_wm_uncertainty=args.wm_threshold)
    decisions = [
        decide_route(stats, thresholds).to_dict()
        for stats in aggregate_learnability(load_episodes(args.episodes))
    ]
    write_json_atomic({"thresholds": thresholds.__dict__, "samples": decisions}, args.output)
    counts: dict[str, int] = {}
    for item in decisions:
        counts[item["route"]] = counts.get(item["route"], 0) + 1
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
