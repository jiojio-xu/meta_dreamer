"""Classify legacy exiD NPZ tracks by their Lanelet2 ramp-to-main semantics.

This distinguishes a bad trajectory selection from a bad SUMO road edge: a
candidate map segment can be a real ramp while some cached tracks begin on the
main road upstream and must be excluded.
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def _utm32_xy(lon: float, lat: float) -> tuple[float, float]:
    a, ecc_sq, k0 = 6378137.0, 0.00669438, 0.9996
    ecc_prime_sq = ecc_sq / (1.0 - ecc_sq)
    lat_rad, lon_rad, origin_rad = map(math.radians, (lat, lon, 9.0))
    n = a / math.sqrt(1.0 - ecc_sq * math.sin(lat_rad) ** 2)
    t, c = math.tan(lat_rad) ** 2, ecc_prime_sq * math.cos(lat_rad) ** 2
    aa = math.cos(lat_rad) * (lon_rad - origin_rad)
    m = a * ((1 - ecc_sq / 4 - 3 * ecc_sq**2 / 64 - 5 * ecc_sq**3 / 256) * lat_rad
             - (3 * ecc_sq / 8 + 3 * ecc_sq**2 / 32 + 45 * ecc_sq**3 / 1024) * math.sin(2 * lat_rad)
             + (15 * ecc_sq**2 / 256 + 45 * ecc_sq**3 / 1024) * math.sin(4 * lat_rad)
             - 35 * ecc_sq**3 / 3072 * math.sin(6 * lat_rad))
    return (
        k0 * n * (aa + (1 - t + c) * aa**3 / 6 + (5 - 18*t + t*t + 72*c - 58*ecc_prime_sq) * aa**5 / 120) + 500000,
        k0 * (m + n * math.tan(lat_rad) * (aa**2 / 2 + (5 - t + 9*c + 4*c*c) * aa**4 / 24
             + (61 - 58*t + t*t + 600*c - 330*ecc_prime_sq) * aa**6 / 720)),
    )


def _inside(point: np.ndarray, polygon: np.ndarray) -> bool:
    x, y = point
    if x < polygon[:, 0].min() or x > polygon[:, 0].max() or y < polygon[:, 1].min() or y > polygon[:, 1].max():
        return False
    inside = False
    for current, previous in zip(polygon, np.roll(polygon, 1, axis=0)):
        if (current[1] > y) != (previous[1] > y):
            crossing = (previous[0] - current[0]) * (y - current[1]) / (previous[1] - current[1]) + current[0]
            if x < crossing:
                inside = not inside
    return inside


def lanelet_classes(osm_path: Path, net_path: Path) -> tuple[dict[int, str], list[tuple[str, np.ndarray]]]:
    root = ET.parse(osm_path).getroot()
    net_root = ET.parse(net_path).getroot()
    offset = tuple(float(v) for v in net_root.find("location").get("netOffset").split(","))
    nodes = {node.get("id"): (float(node.get("lon")), float(node.get("lat"))) for node in root.findall("node")}
    ways = {way.get("id"): [nd.get("ref") for nd in way.findall("nd")] for way in root.findall("way")}
    result, polygons = {}, []
    for relation in root.findall("relation"):
        tags = {tag.get("k"): tag.get("v") for tag in relation.findall("tag")}
        if tags.get("type") == "lanelet":
            semantic = (
                "ramp" if tags.get("onramp") == "yes"
                else "main" if tags.get("subtype") == "highway" else "other"
            )
            result[int(relation.get("id"))] = semantic
            boundaries = {member.get("role"): member.get("ref") for member in relation.findall("member")
                          if member.get("type") == "way" and member.get("role") in {"left", "right"}}
            if not boundaries.get("left") or not boundaries.get("right"):
                continue
            def project(refs: list[str]) -> np.ndarray:
                points = []
                for ref in refs:
                    if ref in nodes:
                        x, y = _utm32_xy(*nodes[ref])
                        points.append((x + offset[0], y + offset[1]))
                return np.asarray(points)
            left, right = project(ways.get(boundaries["left"], [])), project(ways.get(boundaries["right"], []))
            if len(left) >= 2 and len(right) >= 2:
                polygons.append((semantic, np.vstack((left, right[::-1]))))
    return result, polygons


def spatial_class(position: np.ndarray, polygons: list[tuple[str, np.ndarray]]) -> str:
    matches = {semantic for semantic, polygon in polygons if _inside(position, polygon)}
    return next(iter(matches)) if len(matches) == 1 else "unknown" if not matches else "ambiguous"


def classify_track(lanelets: np.ndarray, merge_idx: int, classes: dict[int, str]) -> tuple[str, str]:
    if not 0 <= merge_idx < len(lanelets):
        return "invalid_merge_idx", "invalid"
    start = classes.get(int(lanelets[0]), "unknown")
    pre = lanelets[max(0, merge_idx - 20):merge_idx]
    post = lanelets[merge_idx:min(len(lanelets), merge_idx + 20)]
    strict = (
        len(pre) == 20 and len(post) == 20
        and all(classes.get(int(value)) == "ramp" for value in pre)
        and all(classes.get(int(value)) == "main" for value in post)
    )
    return start, "strict_ramp_to_main" if strict else "not_strict_transition"


def main() -> None:
    parser = argparse.ArgumentParser(description="审计旧 NPZ 中主路误入与真实匝道汇入轨迹")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--lanelet-dir", type=Path, required=True, help="包含 location0.osm ... location6.osm")
    parser.add_argument("--map-dir", type=Path, required=True, help="包含 exid_loc*_orig.net.xml")
    parser.add_argument("--locations", type=int, nargs="+", default=list(range(7)))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    locations = []
    for loc in args.locations:
        classes, polygons = lanelet_classes(
            args.lanelet_dir / f"location{loc}.osm", args.map_dir / f"exid_loc{loc}_orig.net.xml"
        )
        counts, examples = Counter(), defaultdict(list)
        for path in sorted((args.data_dir / f"loc{loc}").glob("rec*/track*.npz")):
            relative = path.relative_to(args.data_dir).as_posix()
            with np.load(path, allow_pickle=False) as data:
                if "lanelet_ids" not in data or "merge_frame_idx" not in data:
                    if "positions" not in data:
                        counts["missing_label_arrays_and_positions"] += 1
                        continue
                    start = spatial_class(np.asarray(data["positions"][0], dtype=np.float64), polygons)
                    counts[f"start_{start}_spatial"] += 1
                    counts["spatial_fallback"] += 1
                    if len(examples[start]) < 10:
                        examples[start].append({"path": relative, "method": "spatial_start"})
                    continue
                lanelets = np.asarray(data["lanelet_ids"], dtype=np.int64)
                merge_idx = int(data["merge_frame_idx"].item())
                start_position = np.asarray(data["positions"][0], dtype=np.float64)
            start, transition = classify_track(lanelets, merge_idx, classes)
            spatial_start = spatial_class(start_position, polygons)
            counts[f"start_{start}_lanelet"] += 1
            counts[f"spatial_agrees_{start == spatial_start}"] += 1
            counts[transition] += 1
            if len(examples[start]) < 10:
                examples[start].append({"path": relative, "merge_idx": merge_idx, "start_lanelet": int(lanelets[0])})
        locations.append({"location_id": loc, "counts": dict(sorted(counts.items())), "examples": dict(examples)})
        print(f"loc{loc}: {dict(sorted(counts.items()))}", flush=True)
    payload = {"schema_version": 1, "strict_rule": "20 ramp frames before merge_idx and 20 main-road frames from merge_idx", "locations": locations}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
