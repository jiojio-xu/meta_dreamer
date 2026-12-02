"""Finalize the researcher-approved start-lane selection.

The preliminary topology scan is used only for the two explicitly flagged
continuations.  Other locations retain the user's confirmed start-lane rule;
their different first-main-edge geometry must not be auto-rejected.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


# loc4/-1 is no longer a ramp-to-main candidate: it runs into the separate
# -27#1 branch and is excluded directly by the v2 start-lane rules.
SPECIAL_TOPOLOGY_LANES = {(1, "-23#2_0"), (1, "-23#4_0")}


def main() -> None:
    parser = argparse.ArgumentParser(description="完成用户确认的匝道起始 lane manifest")
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--preliminary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    preliminary = json.loads(args.preliminary.read_text(encoding="utf-8"))
    allowed = {int(loc): set(lanes) for loc, lanes in rules["allowed_start_lanes"].items()}
    all_records = preliminary["selected"] + preliminary["rejected"]
    selected, rejected = [], []
    counts: dict[int, Counter] = defaultdict(Counter)
    for record in all_records:
        loc, lane = int(record["location_id"]), record["start_lane_id"]
        base = {key: value for key, value in record.items() if key not in {"reason", "status", "target_main_edges", "target_main_hit"}}
        if lane not in allowed[loc]:
            rejected.append({**base, "reason": "start_lane_not_user_allowed"})
            counts[loc]["start_lane_not_user_allowed"] += 1
            continue
        if (loc, lane) in SPECIAL_TOPOLOGY_LANES:
            if record.get("reason") == "never_reaches_target_main_road_near_merge":
                rejected.append({**base, "reason": "remains_on_flagged_ramp_continuation"})
                counts[loc]["remains_on_flagged_ramp_continuation"] += 1
                continue
            selected.append({**base, "status": "selected_user_lane_and_flagged_topology_verified",
                             "target_main_edges": record.get("target_main_edges"),
                             "target_main_hit": record.get("target_main_hit")})
            counts[loc]["selected_flagged_topology_verified"] += 1
        else:
            selected.append({**base, "status": "selected_user_confirmed_start_lane"})
            counts[loc]["selected_user_confirmed_start_lane"] += 1
    payload = {
        "schema_version": 3,
        "purpose": "final researcher-confirmed ramp-to-main merge population",
        "rules": str(args.rules),
        "special_topology_checks": {
            "lanes": [{"location_id": loc, "lane_id": lane} for loc, lane in sorted(SPECIAL_TOPOLOGY_LANES)],
            "meaning": "reject only if the preliminary scan never reaches the configured main-road target near merge_idx",
        },
        "summary": {str(loc): dict(sorted(value.items())) for loc, value in sorted(counts.items())},
        "selected": selected,
        "rejected": rejected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"selected={len(selected)} rejected={len(rejected)} summary={payload['summary']}")


if __name__ == "__main__":
    main()
