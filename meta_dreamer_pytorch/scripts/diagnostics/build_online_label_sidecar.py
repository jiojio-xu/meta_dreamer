#!/usr/bin/env python3
"""Build ramp-to-main-road episode labels and a MetaDrive replay contract.

The output is intentionally a sidecar: legacy NPZ files remain immutable.
Only labels derivable from Lanelet2 are populated here.  Control and safety
fields are marked pending rather than inferred from incompatible offline data.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

PYTORCH_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PYTORCH_ROOT))
from experiment_pipeline.manifest import find_tracks, write_json_atomic


def scalar(data: np.lib.npyio.NpzFile, key: str) -> int:
    value = data[key]
    return int(value.item() if value.ndim == 0 else value)


def load_lanelets(path: Path) -> dict[int, dict]:
    root = ET.parse(path).getroot()
    result = {}
    for relation in root.findall("relation"):
        tags = {tag.get("k"): tag.get("v") for tag in relation.findall("tag")}
        if tags.get("type") != "lanelet":
            continue
        boundaries = {member.get("role"): member.get("ref") for member in relation.findall("member")
                      if member.get("type") == "way" and member.get("role") in {"left", "right"}}
        lanelet_id = int(relation.get("id"))
        result[lanelet_id] = {
            "is_onramp": tags.get("onramp") == "yes",
            "is_main": tags.get("subtype") == "highway" and tags.get("onramp") != "yes",
            "left": boundaries.get("left"), "right": boundaries.get("right"),
        }
    return result


def stable_runs(values: np.ndarray, start: int, end: int) -> list[tuple[int, int, int]]:
    """Return (lanelet_id, first_idx, last_idx_exclusive) for stable ID runs."""
    result = []
    cursor = start
    while cursor < end:
        value = int(values[cursor])
        next_cursor = cursor + 1
        while next_cursor < end and int(values[next_cursor]) == value:
            next_cursor += 1
        result.append((value, cursor, next_cursor))
        cursor = next_cursor
    return result


def lateral_direction(previous: dict | None, current: dict | None) -> str | None:
    """Return a lateral change only; longitudinal lanelet segmentation is None."""
    if previous is None or current is None:
        return None
    if previous.get("left") and previous["left"] == current.get("right"):
        return "inward_left"
    if previous.get("right") and previous["right"] == current.get("left"):
        return "outward_right"
    return None


def ramp_to_main_episode(
    lanelets: np.ndarray, transition_idx: int, catalog: dict[int, dict], stable_frames: int
) -> tuple[dict, list[str]]:
    """Return the only episode within scope: ramp approach through stable entry.

    Later main-road lane changes are deliberately censored.  They are neither
    expert actions nor counterfactual targets for this thesis.
    """
    issues: list[str] = []
    if not 0 <= transition_idx < len(lanelets):
        return {}, ["transition index out of bounds"]
    target_lanelet = int(lanelets[transition_idx])
    if not catalog.get(target_lanelet, {}).get("is_main"):
        issues.append("transition frame is not a main-road lanelet")
    if not catalog.get(int(lanelets[0]), {}).get("is_onramp"):
        issues.append("NPZ does not begin on an on-ramp lanelet")
    stable_end = transition_idx + stable_frames
    stable_window = lanelets[transition_idx:stable_end]
    if stable_end > len(lanelets) or any(not catalog.get(int(lanelet), {}).get("is_main") for lanelet in stable_window):
        issues.append(f"vehicle is not continuously on the main road for {stable_frames} frames")
    else:
        # A physical lane can consist of consecutive Lanelet2 relations, so an
        # ID change alone is not a lane change.  Reject only a lateral move
        # before the required stable-entry window is complete.
        for before_id, after_id in zip(stable_window, stable_window[1:]):
            if int(before_id) != int(after_id) and lateral_direction(
                catalog.get(int(before_id)), catalog.get(int(after_id))
            ) is not None:
                issues.append(f"lateral main-road lane change inside {stable_frames}-frame stability window")
                break
    return {
        "episode_scope": "onramp_approach_to_first_stable_main_lane",
        "episode_start_idx": 0,
        "lanelet_transition_idx": transition_idx,
        "target_main_lanelet_id": target_lanelet,
        "stable_main_lanelet_ids": list(dict.fromkeys(int(lanelet) for lanelet in stable_window)),
        "stable_main_lane_frames_required": stable_frames,
        "episode_end_idx_exclusive": min(stable_end, len(lanelets)),
        "censored_after_idx": min(stable_end, len(lanelets)),
        "censored_behavior": "later_main_road_lane_changes_out_of_scope",
    }, issues


def initial_ramp_class(lanelets: np.ndarray, catalog: dict[int, dict]) -> str:
    """Classify whether an episode actually starts on a separated ramp branch.

    A Lanelet2 ``onramp=yes`` lane that shares a lateral boundary with a
    highway lane is an acceleration/parallel segment already beside the main
    carriageway.  It remains useful context, but is outside the thesis's
    *independent-ramp to main-road merge* population.
    """
    start = catalog.get(int(lanelets[0]), {})
    if not start.get("is_onramp"):
        return "not_onramp_at_start"
    main_boundaries = {
        boundary for lanelet in catalog.values() if lanelet.get("is_main")
        for boundary in (lanelet.get("left"), lanelet.get("right")) if boundary
    }
    start_boundaries = {start.get("left"), start.get("right")} - {None}
    return "mainline_adjacent_onramp" if start_boundaries & main_boundaries else "separated_onramp"


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 online 所需的静态标签 sidecar")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--lanelet-dir", required=True, type=Path)
    parser.add_argument("--semantic-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stable-main-frames", type=int, default=20,
                        help="将首次进入主路认定为稳定汇入所需的连续帧数")
    args = parser.parse_args()

    semantic = {item["source_npz"]: item for item in json.loads(args.semantic_audit.read_text())["tracks"]}
    catalogs: dict[int, dict[int, dict]] = {}
    records = []
    for path in find_tracks(args.data_dir):
        relative = path.relative_to(args.data_dir).as_posix()
        audit = semantic[relative]
        with np.load(path, allow_pickle=False) as data:
            loc, rid, tid = (scalar(data, key) for key in ("location_id", "recording_id", "track_id"))
            merge_idx = scalar(data, "merge_frame_idx")
            lanelets = np.asarray(data["lanelet_ids"], dtype=np.int64)
        if loc not in catalogs:
            catalogs[loc] = load_lanelets(args.lanelet_dir / f"location{loc}.osm")
        episode, episode_issues = ramp_to_main_episode(
            lanelets, merge_idx, catalogs[loc], args.stable_main_frames
        )
        static_status = "ready_for_replay" if audit["status"] == "pass" and not episode_issues else "review_before_replay"
        ramp_class = initial_ramp_class(lanelets, catalogs[loc])
        if static_status != "ready_for_replay":
            research_scope_status = "review_before_scope_selection"
        elif ramp_class == "separated_onramp":
            research_scope_status = "eligible_independent_ramp_merge"
        else:
            research_scope_status = "exclude_mainline_adjacent_onramp"
        record = {
            "schema_version": 2,
            "source_npz": relative, "location_id": loc, "recording_id": rid, "track_id": tid,
            "lanelet_transition_status": audit["status"],
            "lanelet_transition_reason": audit["reason"],
            "static_label_status": static_status,
            "static_label_issues": episode_issues,
            "initial_ramp_class": ramp_class,
            "research_scope_status": research_scope_status,
            **episode,
            "metadrive_replay_required": {
                "applied_actions": "pending",
                "action_valid": "pending",
                "tracking_error": "pending",
                "collision": "pending",
                "out_of_road": "pending",
                "timeout": "pending",
                "min_ttc": "pending",
                "true_merge_success": "pending",
                "environment_reward": "pending",
            },
        }
        records.append(record)

    payload = {
        "schema_version": 2,
        "source_facts": ["bev_images", "positions", "lanelet_ids", "lon_velocities"],
        "legacy_not_online_truth": ["actions", "rewards", "dones"],
        "research_scope": "only ramp approach and first stable entry into the main road; later main-road lane changes are censored",
        "population_rule": "primary experiments use only episodes that begin on a Lanelet2 onramp without a shared lateral boundary with a main-road lanelet",
        "true_merge_success_definition": "first target main lane after the ramp-to-main transition, no collision/out_of_road, stable for the configured replay frames",
        "summary": {
            "tracks": len(records),
            "static_status": dict(sorted(Counter(item["static_label_status"] for item in records).items())),
            "initial_ramp_class": dict(sorted(Counter(item["initial_ramp_class"] for item in records).items())),
            "research_scope_status": dict(sorted(Counter(item["research_scope_status"] for item in records).items())),
            "episode_scope": "onramp_approach_to_first_stable_main_lane",
            "stable_main_frames_required": args.stable_main_frames,
        },
        "tracks": records,
    }
    write_json_atomic(payload, args.output)
    print(f"summary={payload['summary']} output={args.output}")


if __name__ == "__main__":
    main()
