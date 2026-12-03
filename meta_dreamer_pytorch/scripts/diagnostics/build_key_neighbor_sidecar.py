"""Build compact ego/key-neighbour/TTC sidecars from raw exiD CSV tracks.

This script never fabricates online outcomes.  Its reward-related fields are
only geometric shaping components; collision, off-road and terminal reward
must be recorded separately during MetaDrive replay.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def number(row: dict[str, str], name: str, fallback: float = float("nan")) -> float:
    try:
        raw = row.get(name, "")
        return float(raw) if raw not in ("", None) else fallback
    except ValueError:
        return fallback


def main_lanelets(path: Path) -> set[int]:
    root = ET.parse(path).getroot()
    result = set()
    for relation in root.findall("relation"):
        tags = {tag.get("k"): tag.get("v") for tag in relation.findall("tag")}
        if tags.get("type") == "lanelet" and tags.get("subtype") == "highway" and tags.get("onramp") != "yes":
            result.add(int(relation.get("id")))
    return result


def row_state(row: dict[str, str]) -> dict:
    heading = math.radians(number(row, "heading", 0.0))
    vx, vy = number(row, "xVelocity", 0.0), number(row, "yVelocity", 0.0)
    return {
        "track_id": int(row["trackId"]), "x": number(row, "xCenter"), "y": number(row, "yCenter"),
        "heading": heading, "vx": vx, "vy": vy, "speed": math.hypot(vx, vy),
        "ax": number(row, "xAcceleration", 0.0), "ay": number(row, "yAcceleration", 0.0),
        "length": number(row, "length", 4.5), "width": number(row, "width", 2.0),
        "lanelet": int(number(row, "laneletId", -1)), "distance": number(row, "traveledDistance", 0.0),
    }


def candidate_features(ego: dict, other: dict) -> tuple[float, float, float, float]:
    """Return longitudinal edge gap, lateral offset, relative speed and heading cosine."""
    hx, hy = math.cos(ego["heading"]), math.sin(ego["heading"])
    dx, dy = other["x"] - ego["x"], other["y"] - ego["y"]
    center_longitudinal = dx * hx + dy * hy
    lateral = -dx * hy + dy * hx
    gap = center_longitudinal - (ego["length"] + other["length"]) / 2.0 if center_longitudinal >= 0 else center_longitudinal + (ego["length"] + other["length"]) / 2.0
    heading_cos = hx * math.cos(other["heading"]) + hy * math.sin(other["heading"])
    relative_speed = ego["speed"] - other["speed"]
    return gap, lateral, relative_speed, heading_cos


def ttc(gap: float, closing_speed: float, cap: float) -> tuple[float, bool]:
    if gap > 0 and closing_speed > 1e-3:
        return min(gap / closing_speed, cap), True
    return cap, False


def choose_neighbours(ego: dict, others: list[dict], main_ids: set[int], front_range: float, rear_range: float, density_radius: float, ttc_cap: float, lateral_margin: float) -> dict:
    same_direction, current_front, main_front, main_rear = [], [], [], []
    for other in others:
        if other["track_id"] == ego["track_id"]:
            continue
        gap, lateral, relative_speed, heading_cos = candidate_features(ego, other)
        if heading_cos < 0.5:
            continue
        euclidean = math.hypot(other["x"] - ego["x"], other["y"] - ego["y"])
        if euclidean <= density_radius:
            same_direction.append(other)
        if other["lanelet"] == ego["lanelet"] and 0 < gap <= front_range:
            current_front.append((gap, other, relative_speed, lateral))
        if other["lanelet"] in main_ids:
            if 0 < gap <= front_range:
                main_front.append((gap, other, relative_speed, lateral))
            elif -rear_range <= gap < 0:
                main_rear.append((-gap, other, relative_speed, lateral))
    front = min(current_front, key=lambda item: item[0]) if current_front else None
    target_front = min(main_front, key=lambda item: item[0]) if main_front else None
    target_rear = min(main_rear, key=lambda item: item[0]) if main_rear else None

    def laterally_conflicting(other: dict, lateral: float) -> bool:
        # A near-zero longitudinal gap between parallel lanes is not a
        # collision course.  Keep the vehicle as a gap-acceptance neighbour,
        # but activate TTC only once vehicle envelopes can overlap laterally.
        return abs(lateral) <= (ego["width"] + other["width"]) / 2.0 + lateral_margin

    def pack_front(value):
        if value is None:
            return (0.0, 0.0, ttc_cap, 0.0), -1, 0.0, 0.0
        gap, other, rel_speed, lateral = value
        value_ttc, valid = ttc(gap, rel_speed, ttc_cap)
        conflict = laterally_conflicting(other, lateral)
        valid = valid and conflict
        return (gap, rel_speed, value_ttc if valid else ttc_cap, float(valid)), other["track_id"], lateral, float(conflict)

    def pack_rear(value):
        if value is None:
            return (0.0, 0.0, ttc_cap, 0.0), -1, 0.0, 0.0
        gap, other, ego_minus_other_speed, lateral = value
        value_ttc, valid = ttc(gap, -ego_minus_other_speed, ttc_cap)
        conflict = laterally_conflicting(other, lateral)
        valid = valid and conflict
        return (gap, -ego_minus_other_speed, value_ttc if valid else ttc_cap, float(valid)), other["track_id"], lateral, float(conflict)

    current, current_id, current_lateral, current_conflict = pack_front(front)
    target_f, target_f_id, target_f_lateral, target_f_conflict = pack_front(target_front)
    target_r, target_r_id, target_r_lateral, target_r_conflict = pack_rear(target_rear)
    valid_ttcs = [item[2] for item in (current, target_f, target_r) if item[3] > 0]
    return {
        "current_front": current, "target_front": target_f, "target_rear": target_r,
        "current_front_id": current_id, "target_front_id": target_f_id, "target_rear_id": target_r_id,
        "current_front_lateral": current_lateral, "target_front_lateral": target_f_lateral,
        "target_rear_lateral": target_r_lateral, "current_front_lateral_conflict": current_conflict,
        "target_front_lateral_conflict": target_f_conflict, "target_rear_lateral_conflict": target_r_conflict,
        "local_same_direction_count": len(same_direction),
        "min_ttc": min(valid_ttcs) if valid_ttcs else ttc_cap,
        "min_ttc_valid": float(bool(valid_ttcs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="从原始 exiD CSV 构建关键邻车和 TTC sidecar")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--raw-csv-dir", type=Path, required=True)
    parser.add_argument("--lanelet-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--front-range-m", type=float, default=60.0)
    parser.add_argument("--rear-range-m", type=float, default=40.0)
    parser.add_argument("--density-radius-m", type=float, default=60.0)
    parser.add_argument("--ttc-cap-s", type=float, default=10.0)
    parser.add_argument("--lateral-conflict-margin-m", type=float, default=0.5,
                        help="extra envelope margin before a gap-acceptance neighbour activates TTC")
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    episodes = [item for rows in selection["selections"].values() for item in rows]
    by_recording: dict[int, list[dict]] = defaultdict(list)
    for item in episodes:
        by_recording[int(item["recording_id"])].append(item)
    catalog: dict[int, set[int]] = {}
    index, summary = [], Counter()
    for recording_id, requested in sorted(by_recording.items()):
        loc = int(requested[0]["location_id"])
        if loc not in catalog:
            catalog[loc] = main_lanelets(args.lanelet_dir / f"location{loc}.osm")
        requested_tracks = {int(item["track_id"]) for item in requested}
        csv_path = args.raw_csv_dir / f"{recording_id:02d}_tracks.csv"
        ego_rows: dict[int, list[dict]] = defaultdict(list)
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                track_id = int(row["trackId"])
                if track_id in requested_tracks:
                    ego_rows[track_id].append(row)
        target_frames = {int(row["frame"]) for rows in ego_rows.values() for row in rows}
        context_by_frame: dict[int, list[dict]] = defaultdict(list)
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                frame = int(row["frame"])
                if frame in target_frames:
                    context_by_frame[frame].append(row)
        for item in requested:
            track_id = int(item["track_id"])
            rows = sorted(ego_rows[track_id], key=lambda row: int(row["frame"]))
            n = len(rows)
            frames = np.empty(n, dtype=np.int32)
            ego_state = np.empty((n, 9), dtype=np.float32)
            current_front = np.empty((n, 4), dtype=np.float32)
            target_front = np.empty((n, 4), dtype=np.float32)
            target_rear = np.empty((n, 4), dtype=np.float32)
            current_front_id = np.full(n, -1, dtype=np.int32)
            target_front_id = np.full(n, -1, dtype=np.int32)
            target_rear_id = np.full(n, -1, dtype=np.int32)
            current_front_lateral = np.zeros(n, dtype=np.float32)
            target_front_lateral = np.zeros(n, dtype=np.float32)
            target_rear_lateral = np.zeros(n, dtype=np.float32)
            current_front_lateral_conflict = np.zeros(n, dtype=np.float32)
            target_front_lateral_conflict = np.zeros(n, dtype=np.float32)
            target_rear_lateral_conflict = np.zeros(n, dtype=np.float32)
            density = np.empty(n, dtype=np.float32)
            min_ttc = np.empty(n, dtype=np.float32)
            min_ttc_valid = np.empty(n, dtype=np.float32)
            progress_delta = np.zeros(n, dtype=np.float32)
            previous_distance = None
            for i, row in enumerate(rows):
                frame = int(row["frame"]); ego = row_state(row)
                others = [row_state(other) for other in context_by_frame[frame]]
                features = choose_neighbours(ego, others, catalog[loc], args.front_range_m, args.rear_range_m, args.density_radius_m, args.ttc_cap_s, args.lateral_conflict_margin_m)
                frames[i] = frame
                ego_state[i] = (ego["x"], ego["y"], ego["heading"], ego["speed"], ego["vx"], ego["vy"], ego["ax"], ego["ay"], ego["lanelet"])
                current_front[i], target_front[i], target_rear[i] = features["current_front"], features["target_front"], features["target_rear"]
                current_front_id[i], target_front_id[i], target_rear_id[i] = features["current_front_id"], features["target_front_id"], features["target_rear_id"]
                current_front_lateral[i], target_front_lateral[i], target_rear_lateral[i] = features["current_front_lateral"], features["target_front_lateral"], features["target_rear_lateral"]
                current_front_lateral_conflict[i], target_front_lateral_conflict[i], target_rear_lateral_conflict[i] = features["current_front_lateral_conflict"], features["target_front_lateral_conflict"], features["target_rear_lateral_conflict"]
                density[i], min_ttc[i], min_ttc_valid[i] = features["local_same_direction_count"], features["min_ttc"], features["min_ttc_valid"]
                # ``rows`` retains raw CSV strings, so explicitly use the
                # numeric state.  This is a bounded geometric shaping signal,
                # not a replay reward.
                if previous_distance is not None:
                    progress_delta[i] = float(np.clip(ego["distance"] - previous_distance, -5.0, 5.0))
                previous_distance = ego["distance"]
            output = args.output_dir / item["split"] / f"loc{loc}" / f"rec{recording_id:02d}" / f"track{track_id}.npz"
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output, frame=frames, ego_state=ego_state, current_front=current_front,
                target_main_front=target_front, target_main_rear=target_rear,
                current_front_track_id=current_front_id, target_main_front_track_id=target_front_id,
                target_main_rear_track_id=target_rear_id,
                current_front_lateral_m=current_front_lateral, target_main_front_lateral_m=target_front_lateral,
                target_main_rear_lateral_m=target_rear_lateral,
                current_front_lateral_conflict=current_front_lateral_conflict,
                target_main_front_lateral_conflict=target_front_lateral_conflict,
                target_main_rear_lateral_conflict=target_rear_lateral_conflict,
                local_same_direction_count=density, min_ttc=min_ttc, min_ttc_valid=min_ttc_valid,
                offline_progress_delta=progress_delta, sample_id=np.asarray(item["sample_id"]),
                phase_label=np.asarray(item["phase_label"]), completion_frame=np.asarray(item["mainline_stable_frame"] if item["mainline_stable_frame"] is not None else -1, dtype=np.int32),
                online_outcome_pending=np.asarray(True),
            )
            index.append({"sample_id": item["sample_id"], "split": item["split"], "location_id": loc, "recording_id": recording_id, "track_id": track_id, "data_path": output.relative_to(args.output_dir).as_posix(), "n_frames": n})
            summary[item["split"]] += 1
        print(f"recording={recording_id:02d} sidecars={len(requested)}", flush=True)
    payload = {
        "schema_version": 1,
        "purpose": "CPU-extracted state/key-neighbour/TTC sidecars; online collision, off-road, applied action and terminal reward remain pending MetaDrive replay",
        "source_selection": str(args.selection),
        "definition": {"front_range_m": args.front_range_m, "rear_range_m": args.rear_range_m, "density_radius_m": args.density_radius_m, "ttc_cap_s": args.ttc_cap_s, "lateral_conflict_margin_m": args.lateral_conflict_margin_m, "ttc_rule": "TTC is valid only when a same-direction selected neighbour has positive closing speed and laterally overlapping vehicle envelopes."},
        "summary": dict(sorted(summary.items())), "samples": index,
    }
    (args.output_dir / "sidecar_manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
