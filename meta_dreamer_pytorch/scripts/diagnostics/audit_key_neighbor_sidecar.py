"""Audit key-neighbour/TTC sidecars at the manually labelled merge interval.

This is a data-quality diagnostic, not a reward generator.  It reports the
selected front/rear vehicles, gaps and TTC at corridor entry, mainline crossing
and stable mainline entry so numerical edge cases are reviewed before training.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def at_frame(array: np.ndarray, frames: np.ndarray, target: int | None) -> tuple[int | None, dict | None]:
    if target is None or len(frames) == 0:
        return None, None
    index = int(np.abs(frames - int(target)).argmin())
    return index, {"raw_frame": int(frames[index]), "frame_offset": int(frames[index] - int(target))}


def neighbour_payload(data: np.lib.npyio.NpzFile, index: int, prefix: str) -> dict:
    fields = {
        "current_front": ("current_front", "current_front_track_id"),
        "target_main_front": ("target_main_front", "target_main_front_track_id"),
        "target_main_rear": ("target_main_rear", "target_main_rear_track_id"),
    }
    array_name, id_name = fields[prefix]
    gap, closing, ttc, valid = (float(x) for x in data[array_name][index])
    return {
        "track_id": int(data[id_name][index]), "gap_m": gap, "closing_speed_mps": closing,
        "ttc_s": ttc, "ttc_valid": bool(valid),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--sidecar-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--low-ttc-s", type=float, default=1.5)
    p.add_argument("--near-overlap-m", type=float, default=0.5)
    args = p.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    summaries: dict[int, Counter] = defaultdict(Counter)
    all_items, review = [], []
    for split, rows in selection["selections"].items():
        for item in rows:
            loc, rec, track = int(item["location_id"]), int(item["recording_id"]), int(item["track_id"])
            path = args.sidecar_root / split / f"loc{loc}" / f"rec{rec:02d}" / f"track{track}.npz"
            if not path.exists():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as data:
                frames = data["frame"].astype(int)
                events, flags = {}, set()
                for name, raw_frame in (("corridor_entry", item.get("merge_zone_entry_frame")),
                                        ("mainline_cross", item.get("mainline_cross_frame")),
                                        ("mainline_stable", item.get("mainline_stable_frame"))):
                    index, payload = at_frame(data, frames, raw_frame)
                    if index is None:
                        continue
                    payload["min_ttc_s"] = float(data["min_ttc"][index])
                    payload["min_ttc_valid"] = bool(data["min_ttc_valid"][index])
                    payload["neighbours"] = {key: neighbour_payload(data, index, key) for key in (
                        "current_front", "target_main_front", "target_main_rear")}
                    events[name] = payload
                entry_i, _ = at_frame(data, frames, item.get("merge_zone_entry_frame"))
                stable_i, _ = at_frame(data, frames, item.get("mainline_stable_frame"))
                if entry_i is not None and stable_i is not None:
                    lo, hi = sorted((entry_i, stable_i))
                    active = data["min_ttc_valid"][lo:hi + 1].astype(bool)
                    if active.any():
                        candidate = np.where(active, data["min_ttc"][lo:hi + 1], np.inf)
                        local_index = int(candidate.argmin())
                        min_index = lo + local_index
                        interval_min = float(data["min_ttc"][min_index])
                        interval_min_detail = {
                            "raw_frame": int(frames[min_index]),
                            "neighbours": {key: neighbour_payload(data, min_index, key) for key in (
                                "current_front", "target_main_front", "target_main_rear")},
                        }
                    else:
                        interval_min = None
                        interval_min_detail = None
                else:
                    interval_min = None
                    interval_min_detail = None
                if interval_min is not None and interval_min < args.low_ttc_s:
                    flags.add("low_ttc_in_merge_interval")
                for event in events.values():
                    for neighbour in event["neighbours"].values():
                        if neighbour["ttc_valid"] and neighbour["gap_m"] < args.near_overlap_m:
                            flags.add("near_overlap_selected_neighbour")
                payload = {
                    "sample_id": item["sample_id"], "split": split, "location_id": loc,
                    "recording_id": rec, "track_id": track, "start_lane_id": item["start_lane_id"],
                    "merge_interval_min_ttc_s": interval_min, "merge_interval_min_detail": interval_min_detail,
                    "events": events, "flags": sorted(flags),
                }
                all_items.append(payload)
                summaries[loc]["samples"] += 1
                summaries[loc]["low_ttc_in_merge_interval"] += int("low_ttc_in_merge_interval" in flags)
                summaries[loc]["near_overlap_selected_neighbour"] += int("near_overlap_selected_neighbour" in flags)
                if flags:
                    review.append(payload)
    result = {
        "schema_version": 1,
        "purpose": "key-neighbour/TTC quality audit before reward or policy training",
        "source_selection": str(args.selection), "sidecar_root": str(args.sidecar_root),
        "thresholds": {"low_ttc_s": args.low_ttc_s, "near_overlap_m": args.near_overlap_m},
        "summary_by_location": {str(k): dict(v) for k, v in sorted(summaries.items())},
        "n_review": len(review), "review_samples": review, "all_samples": all_items,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n": len(all_items), "n_review": len(review), "summary": result["summary_by_location"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
