"""Build deterministic, reviewable samples for geometry and label audits.

The audit manifest deliberately contains only references to immutable source NPZ
files.  Reviewers can attach their findings in a separate sidecar without
modifying cached BEV observations or heuristic labels.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .manifest import TRACK_PATTERN, _location_from_path, find_tracks, write_json_atomic


def select_audit_sample(manifest: dict[str, Any], per_location: int) -> list[dict[str, Any]]:
    """Select duration-spread samples while preserving each available recording.

    Tracks are sorted by recording and length, then sampled at evenly spaced
    ranks.  This is deterministic and works before raw CSV-derived density
    statistics are available.  It never claims to be a representative sample
    for locations absent from the supplied manifest.
    """
    if per_location <= 0:
        raise ValueError("per_location must be positive")
    by_location: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in manifest.get("tracks", []):
        if item.get("status") == "valid":
            by_location[int(item["location_id"])].append(item)

    selected: list[dict[str, Any]] = []
    for location_id, tracks in sorted(by_location.items()):
        ordered = sorted(tracks, key=lambda x: (x["recording_id"], x["frames"], x["track_id"]))
        count = min(per_location, len(ordered))
        # Integer rank interpolation avoids a NumPy dependency in this small CLI.
        ranks = sorted({round(i * (len(ordered) - 1) / max(count - 1, 1)) for i in range(count)})
        for rank in ranks:
            track = ordered[rank]
            selected.append({
                "audit_status": "pending_geometry_and_label_audit",
                "source_npz": track["path"],
                "location_id": location_id,
                "recording_id": track["recording_id"],
                "track_id": track["track_id"],
                "frames": track["frames"],
                "source_bytes": track["bytes"],
                "decision": None,
                "notes": [],
            })
    return selected


def _scalar(data: np.lib.npyio.NpzFile, key: str, default: Any = None) -> Any:
    if key not in data:
        return default
    value = data[key]
    return value.item() if value.ndim == 0 else value


def _merge_index_lookup(cache_path: Path) -> dict[tuple[int, int, int], int]:
    with cache_path.open(encoding="utf-8") as stream:
        raw = json.load(stream)
    result: dict[tuple[int, int, int], int] = {}
    for location, entries in raw.items():
        for entry in entries:
            result[(int(location), int(entry["rid"]), int(entry["tid"]))] = int(entry["merge_idx"])
    return result


def audit_source_alignment(
    data_dir: Path,
    raw_csv_dir: Path,
    merge_cache_path: Path,
    atol: float = 1e-3,
) -> dict[str, Any]:
    """Verify cached NPZ tracks are byte-for-byte coordinate-aligned to source CSV.

    This verifies ingestion integrity only.  A passing record still needs the
    later semantic audit of lane assignment, merge success and risk labels.
    """
    import pandas as pd

    cache = _merge_index_lookup(merge_cache_path)
    raw_by_recording: dict[int, Any] = {}
    records: list[dict[str, Any]] = []
    for path in find_tracks(data_dir):
        result: dict[str, Any] = {
            "source_npz": path.relative_to(data_dir).as_posix(),
            "status": "pass",
            "issues": [],
            "semantic_label_status": "requires_geometric_semantic_audit",
        }
        try:
            with np.load(path, allow_pickle=False) as data:
                fallback_tid = int(TRACK_PATTERN.fullmatch(path.stem).group(1))
                path_loc = _location_from_path(path)
                location_id = int(_scalar(data, "location_id", -1 if path_loc is None else path_loc))
                recording_id = int(_scalar(data, "recording_id", -1))
                track_id = int(_scalar(data, "track_id", fallback_tid))
                positions = np.asarray(data["positions"], dtype=np.float64)
                merge_idx = int(_scalar(data, "merge_frame_idx", -1))
                frame_count = len(data["actions"])

            result.update({
                "location_id": location_id,
                "recording_id": recording_id,
                "track_id": track_id,
                "frames": frame_count,
                "merge_frame_idx": merge_idx,
            })
            if positions.shape != (frame_count, 2):
                result["issues"].append(f"positions shape {positions.shape} != ({frame_count}, 2)")
            if not 0 <= merge_idx < frame_count:
                result["issues"].append("merge_frame_idx out of bounds")

            expected_merge = cache.get((location_id, recording_id, track_id))
            if expected_merge is None:
                result["issues"].append("trajectory absent from merge cache")
            elif expected_merge != merge_idx:
                result["issues"].append(
                    f"merge cache mismatch: npz={merge_idx}, cache={expected_merge}"
                )

            if recording_id not in raw_by_recording:
                csv_path = raw_csv_dir / f"{recording_id:02d}_tracks.csv"
                if not csv_path.is_file():
                    raise FileNotFoundError(f"missing raw CSV: {csv_path.name}")
                raw_by_recording[recording_id] = pd.read_csv(csv_path, low_memory=False)
            raw = raw_by_recording[recording_id]
            ego = raw[raw["trackId"] == track_id].sort_values("frame")
            if len(ego) != frame_count:
                result["issues"].append(f"raw frame count {len(ego)} != npz {frame_count}")
            else:
                raw_positions = ego[["xCenter", "yCenter"]].to_numpy(dtype=np.float64)
                error = float(np.max(np.abs(raw_positions - positions)))
                result["max_coordinate_abs_error_m"] = error
                if error > atol:
                    result["issues"].append(f"coordinate mismatch {error:.6f}m > {atol:.6f}m")
                frame_ids = ego["frame"].to_numpy(dtype=np.int64)
                if len(frame_ids) > 1 and not np.all(np.diff(frame_ids) == 1):
                    result["issues"].append("raw frame IDs are not contiguous")
        except Exception as exc:
            result["issues"].append(f"read failure: {type(exc).__name__}: {exc}")

        if result["issues"]:
            result["status"] = "fail"
        records.append(result)

    failed = [item for item in records if item["status"] == "fail"]
    return {
        "schema_version": 1,
        "purpose": "ingestion_and_coordinate_alignment_only",
        "data_root": str(data_dir.resolve()),
        "raw_csv_root": str(raw_csv_dir.resolve()),
        "merge_cache": str(merge_cache_path.resolve()),
        "coordinate_atol_m": atol,
        "summary": {
            "total": len(records),
            "pass": len(records) - len(failed),
            "fail": len(failed),
            "max_coordinate_abs_error_m": max(
                (item.get("max_coordinate_abs_error_m", 0.0) for item in records), default=0.0
            ),
        },
        "tracks": records,
    }


DRIVABLE_LANE_TYPES = {"driving", "stop", "restricted", "entry", "exit", "offRamp", "onRamp"}


def _lane_segments(net_path: Path) -> tuple[np.ndarray, np.ndarray]:
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    root = ET.parse(net_path).getroot()
    for edge in root.findall("edge"):
        for lane in edge.findall("lane"):
            if lane.get("type") not in DRIVABLE_LANE_TYPES:
                continue
            raw = lane.get("shape", "").split()
            if len(raw) < 2:
                continue
            points = np.asarray([[float(v) for v in item.split(",")[:2]] for item in raw])
            starts.append(points[:-1])
            ends.append(points[1:])
    if not starts:
        raise ValueError(f"no drivable lane segments found in {net_path}")
    return np.concatenate(starts), np.concatenate(ends)


def _distance_to_segments(points: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Return nearest polyline-segment distance for each point without SUMO bindings."""
    vector = ends - starts
    denom = np.sum(vector * vector, axis=1)
    result = np.empty(len(points), dtype=np.float64)
    for begin in range(0, len(points), 256):
        batch = points[begin:begin + 256]
        rel = batch[:, None, :] - starts[None, :, :]
        projection = np.clip(np.sum(rel * vector[None, :, :], axis=2) / denom[None, :], 0.0, 1.0)
        closest = starts[None, :, :] + projection[:, :, None] * vector[None, :, :]
        result[begin:begin + len(batch)] = np.sqrt(np.sum((batch[:, None, :] - closest) ** 2, axis=2)).min(axis=1)
    return result


def audit_map_geometry(
    data_dir: Path,
    map_dir: Path,
    max_p95_centerline_distance_m: float = 5.0,
    frame_stride: int = 5,
) -> dict[str, Any]:
    """Flag trajectory/map geometry candidates for visual review.

    Distance to a lane centerline is a screening signal, not a success label:
    a vehicle may legitimately be lateral to the centerline.  Therefore failed
    records are labelled ``review`` rather than automatically ``rerender``.
    """
    if frame_stride <= 0:
        raise ValueError("frame_stride must be positive")
    segments: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    records: list[dict[str, Any]] = []
    for path in find_tracks(data_dir):
        result: dict[str, Any] = {
            "source_npz": path.relative_to(data_dir).as_posix(),
            "status": "review",
            "decision": "pending_visual_map_review",
        }
        try:
            with np.load(path, allow_pickle=False) as data:
                path_loc = _location_from_path(path)
                location_id = int(_scalar(data, "location_id", -1 if path_loc is None else path_loc))
                positions = np.asarray(data["positions"], dtype=np.float64)
            if location_id not in segments:
                segments[location_id] = _lane_segments(map_dir / f"exid_loc{location_id}_orig.net.xml")
            distances = _distance_to_segments(positions[::frame_stride], *segments[location_id])
            p95 = float(np.quantile(distances, 0.95))
            result.update({
                "location_id": location_id,
                "sampled_frames": int(len(distances)),
                "centerline_distance_median": float(np.median(distances)),
                "centerline_distance_p95": p95,
                "centerline_distance_max": float(np.max(distances)),
            })
            if p95 <= max_p95_centerline_distance_m:
                result["status"] = "pass"
                result["decision"] = "eligible_for_label_audit"
            else:
                result["reason"] = (
                    f"p95 centerline distance {p95:.3f}m > "
                    f"screening threshold {max_p95_centerline_distance_m:.3f}m"
                )
        except Exception as exc:
            result["status"] = "review"
            result["reason"] = f"read failure: {type(exc).__name__}: {exc}"
        records.append(result)

    reviews = [item for item in records if item["status"] != "pass"]
    return {
        "schema_version": 1,
        "purpose": "map_geometry_screening_not_semantic_ground_truth",
        "data_root": str(data_dir.resolve()),
        "map_root": str(map_dir.resolve()),
        "frame_stride": frame_stride,
        "p95_centerline_threshold_m": max_p95_centerline_distance_m,
        "summary": {"total": len(records), "pass": len(records) - len(reviews), "review": len(reviews)},
        "tracks": records,
    }


def audit_sumo_endpoint_topology(
    map_dir: Path,
    endpoint_config: Path,
    cluster_radius_m: float = 12.0,
) -> dict[str, Any]:
    """Audit every configured geometric merge endpoint against SUMO topology.

    ``merge_endpoints.json`` is extracted at connector/lane granularity.  Thus
    several entries can describe one physical merge zone when they are nearby
    *and* enter the same downstream road edge.  This report keeps the raw
    endpoints but explicitly classifies that distinction; it never silently
    collapses labels used by old experiments.
    """
    with endpoint_config.open(encoding="utf-8") as stream:
        config = json.load(stream)
    locations: list[dict[str, Any]] = []
    total_endpoints = 0
    total_groups = 0
    total_invalid = 0
    for location_text in sorted(config, key=int):
        location_id = int(location_text)
        net_path = map_dir / f"exid_loc{location_id}_orig.net.xml"
        root = ET.parse(net_path).getroot()
        edges = {edge.get("id", ""): edge for edge in root.findall("edge")}
        lanes = {
            lane.get("id", "")
            for edge in edges.values() for lane in edge.findall("lane")
        }
        internal_lanes = {
            lane.get("id", "") for edge in edges.values()
            if edge.get("function") == "internal" for lane in edge.findall("lane")
        }
        connections = root.findall("connection")
        via_lanes = {lane_id for conn in connections for lane_id in conn.get("via", "").split()}
        missing_via_lanes = sorted(via_lanes - lanes)
        group_reports: list[dict[str, Any]] = []
        for group_index, group in enumerate(config[location_text]["ramp_groups"]):
            entries: list[dict[str, Any]] = []
            for endpoint in group["merge_endpoints"]:
                edge_id = endpoint.get("edge", "")
                outgoing = [conn for conn in connections if conn.get("from") == edge_id]
                targets = sorted({conn.get("to", "") for conn in outgoing if conn.get("to") in edges})
                referenced_via = sorted({lane_id for conn in outgoing for lane_id in conn.get("via", "").split()})
                entry_issues: list[str] = []
                if edge_id not in edges:
                    entry_issues.append("endpoint edge missing from net")
                if not outgoing:
                    entry_issues.append("endpoint edge has no outgoing connection")
                if not targets:
                    entry_issues.append("endpoint edge has no normal-road target")
                if any(lane_id not in lanes for lane_id in referenced_via):
                    entry_issues.append("connection references missing internal lane")
                entries.append({
                    "edge": edge_id,
                    "xy": [float(endpoint["x"]), float(endpoint["y"])],
                    "downstream_edges": targets,
                    "via_lanes": referenced_via,
                    "status": "pass" if not entry_issues else "fail",
                    "issues": entry_issues,
                })

            # Connected components define physical merge zones: nearby is not
            # enough—parallel candidates must enter the same downstream edge.
            parents = list(range(len(entries)))
            def find(index: int) -> int:
                while parents[index] != index:
                    parents[index] = parents[parents[index]]
                    index = parents[index]
                return index
            def join(left: int, right: int) -> None:
                left, right = find(left), find(right)
                if left != right:
                    parents[right] = left
            for left in range(len(entries)):
                for right in range(left + 1, len(entries)):
                    distance = float(np.linalg.norm(np.asarray(entries[left]["xy"]) - np.asarray(entries[right]["xy"])))
                    shared_target = set(entries[left]["downstream_edges"]) & set(entries[right]["downstream_edges"])
                    if distance <= cluster_radius_m and shared_target:
                        join(left, right)
            clusters: dict[int, list[int]] = defaultdict(list)
            for index in range(len(entries)):
                clusters[find(index)].append(index)
            for zone_id, indexes in enumerate(clusters.values()):
                for index in indexes:
                    entries[index]["physical_merge_zone_id"] = zone_id
            zone_count = len(clusters)
            if len(entries) == 1:
                classification = "single_terminal_endpoint"
            elif zone_count == 1:
                classification = "parallel_connector_endpoints_one_physical_zone"
            else:
                classification = "multiple_terminal_branches"
            group_reports.append({
                "group_index": group_index,
                "ramp_edges": group["edges"],
                "classification": classification,
                "physical_merge_zone_count": zone_count,
                "raw_endpoint_count": len(entries),
                "endpoints": entries,
            })
            total_endpoints += len(entries)
            total_groups += 1
            total_invalid += sum(item["status"] != "pass" for item in entries)
        locations.append({
            "location_id": location_id,
            "net_path": str(net_path.resolve()),
            "internal_lane_count": len(internal_lanes),
            "referenced_internal_lane_count": len(via_lanes),
            "missing_via_lane_references": missing_via_lanes,
            "unreferenced_internal_lanes": sorted(internal_lanes - via_lanes),
            "status": "pass" if not missing_via_lanes else "fail",
            "ramp_groups": group_reports,
        })
    return {
        "schema_version": 1,
        "purpose": "SUMO_connector_and_merge_endpoint_topology_audit",
        "scope_warning": (
            "This validates SUMO connector references only. Raw endpoint edges and "
            "their visualisation are not authoritative on-ramp semantics; use "
            "Lanelet2 onramp=yes plus trajectory scope selection for that purpose."
        ),
        "endpoint_config": str(endpoint_config.resolve()),
        "map_root": str(map_dir.resolve()),
        "physical_zone_cluster_radius_m": cluster_radius_m,
        "summary": {
            "locations": len(locations), "ramp_groups": total_groups,
            "raw_endpoints": total_endpoints, "invalid_endpoints": total_invalid,
        },
        "locations": locations,
    }


def triage_audit_reports(source_report: dict[str, Any], geometry_report: dict[str, Any]) -> dict[str, Any]:
    """Merge non-destructive audit reports into A/B/C *candidates*.

    A geometry screen cannot prove a rendering failure.  Consequently class C
    means "visual review required", never "delete or regenerate immediately".
    """
    source = {item["source_npz"]: item for item in source_report["tracks"]}
    geometry = {item["source_npz"]: item for item in geometry_report["tracks"]}
    records: list[dict[str, Any]] = []
    for path in sorted(set(source) | set(geometry)):
        src, geo = source.get(path), geometry.get(path)
        if src is None or src.get("status") != "pass":
            candidate, reason = "C_review_or_recollect", "source trajectory/cache alignment failed or is missing"
        elif geo is None or geo.get("status") != "pass":
            candidate, reason = "C_visual_map_review", "map geometry screen requires visual verification"
        else:
            candidate, reason = "B_relabel", "source alignment passes; semantic labels still require recomputation"
        records.append({
            "source_npz": path,
            "candidate": candidate,
            "reason": reason,
            "location_id": (src or geo).get("location_id"),
            "recording_id": (src or {}).get("recording_id"),
            "track_id": (src or {}).get("track_id"),
            "centerline_distance_p95": (geo or {}).get("centerline_distance_p95"),
        })
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        counts[record["candidate"]] += 1
    return {
        "schema_version": 1,
        "purpose": "non_destructive_data_triage",
        "caveat": "C is a visual-review queue, not an automatic rerender decision.",
        "summary": {"total": len(records), "candidates": dict(sorted(counts.items()))},
        "tracks": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="从固定 NPZ manifest 生成审计抽样清单")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-location", type=int, default=40)
    parser.add_argument("--data-dir", type=Path, help="启用 NPZ--原始 CSV 对齐审计")
    parser.add_argument("--raw-csv-dir", type=Path, help="原始 exiD *_tracks.csv 所在目录")
    parser.add_argument("--merge-cache", type=Path, help="exid_merge_cache.json")
    parser.add_argument("--map-dir", type=Path, help="包含 exid_loc*_orig.net.xml 的目录")
    parser.add_argument("--source-report", type=Path, help="已生成的源轨迹对齐报告")
    parser.add_argument("--geometry-report", type=Path, help="已生成的地图几何报告")
    parser.add_argument("--endpoint-config", type=Path, help="启用全部 location 的 SUMO endpoint 拓扑审计")
    parser.add_argument("--cluster-radius-m", type=float, default=12.0,
                        help="相邻且进入同一主路时合并为一个物理 merge zone 的半径")
    args = parser.parse_args()

    if args.endpoint_config is not None:
        if args.map_dir is None:
            parser.error("endpoint 拓扑审计必须同时提供 --map-dir 和 --endpoint-config")
        report = audit_sumo_endpoint_topology(args.map_dir, args.endpoint_config, args.cluster_radius_m)
        write_json_atomic(report, args.output)
        summary = report["summary"]
        print(
            f"完成: locations={summary['locations']} groups={summary['ramp_groups']} "
            f"endpoints={summary['raw_endpoints']} invalid={summary['invalid_endpoints']} output={args.output}"
        )
        return

    triage_args = (args.source_report, args.geometry_report)
    if any(triage_args):
        if not all(triage_args):
            parser.error("合并清单必须同时提供 --source-report 和 --geometry-report")
        with args.source_report.open(encoding="utf-8") as stream:
            source_report = json.load(stream)
        with args.geometry_report.open(encoding="utf-8") as stream:
            geometry_report = json.load(stream)
        report = triage_audit_reports(source_report, geometry_report)
        write_json_atomic(report, args.output)
        print(f"完成: {report['summary']['candidates']} output={args.output}")
        return

    alignment_args = (args.raw_csv_dir, args.merge_cache)
    if any(alignment_args):
        if args.data_dir is None or not all(alignment_args):
            parser.error("源轨迹对齐审计必须同时提供 --data-dir、--raw-csv-dir、--merge-cache")
        report = audit_source_alignment(args.data_dir, args.raw_csv_dir, args.merge_cache)
        write_json_atomic(report, args.output)
        summary = report["summary"]
        print(f"完成: pass={summary['pass']} fail={summary['fail']} output={args.output}")
        return

    if args.data_dir is not None or args.map_dir is not None:
        if args.data_dir is None or args.map_dir is None:
            parser.error("地图几何审计必须同时提供 --data-dir 和 --map-dir")
        report = audit_map_geometry(args.data_dir, args.map_dir)
        write_json_atomic(report, args.output)
        summary = report["summary"]
        print(f"完成: pass={summary['pass']} review={summary['review']} output={args.output}")
        return

    if args.manifest is None:
        parser.error("抽样模式需要提供 --manifest")

    with args.manifest.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    sample = select_audit_sample(manifest, args.per_location)
    result = {
        "schema_version": 1,
        "source_manifest": str(args.manifest.resolve()),
        "per_location_target": args.per_location,
        "locations_present": sorted({item["location_id"] for item in sample}),
        "sample_count": len(sample),
        "tracks": sample,
    }
    write_json_atomic(result, args.output)
    print(
        f"完成: sample={result['sample_count']} "
        f"locations={result['locations_present']} output={args.output}"
    )


if __name__ == "__main__":
    main()
