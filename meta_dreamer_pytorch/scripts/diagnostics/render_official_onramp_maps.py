"""Render official exiD Lanelet2 on-ramps over the SUMO maps.

Only Lanelet2 relations tagged ``onramp=yes`` are blue.  In particular, this
does not infer ramps from heuristic trajectory points or from old SUMO-edge
endpoint candidates, which can include main-road upstream segments.
"""
from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def utm32_xy(lon: float, lat: float) -> tuple[float, float]:
    """WGS84 longitude/latitude to UTM zone 32N metres (dependency-free)."""
    a, ecc_sq, k0 = 6378137.0, 0.00669438, 0.9996
    ecc_prime_sq = ecc_sq / (1.0 - ecc_sq)
    lat_rad, lon_rad, origin_rad = map(math.radians, (lat, lon, 9.0))
    n = a / math.sqrt(1.0 - ecc_sq * math.sin(lat_rad) ** 2)
    t = math.tan(lat_rad) ** 2
    c = ecc_prime_sq * math.cos(lat_rad) ** 2
    aa = math.cos(lat_rad) * (lon_rad - origin_rad)
    m = a * ((1 - ecc_sq / 4 - 3 * ecc_sq**2 / 64 - 5 * ecc_sq**3 / 256) * lat_rad
             - (3 * ecc_sq / 8 + 3 * ecc_sq**2 / 32 + 45 * ecc_sq**3 / 1024) * math.sin(2 * lat_rad)
             + (15 * ecc_sq**2 / 256 + 45 * ecc_sq**3 / 1024) * math.sin(4 * lat_rad)
             - (35 * ecc_sq**3 / 3072) * math.sin(6 * lat_rad))
    easting = k0 * n * (aa + (1 - t + c) * aa**3 / 6
                        + (5 - 18 * t + t**2 + 72 * c - 58 * ecc_prime_sq) * aa**5 / 120) + 500000.0
    northing = k0 * (m + n * math.tan(lat_rad) * (aa**2 / 2
                     + (5 - t + 9 * c + 4 * c**2) * aa**4 / 24
                     + (61 - 58 * t + t**2 + 600 * c - 330 * ecc_prime_sq) * aa**6 / 720))
    return easting, northing


def sumo_lanes(net_path: Path) -> tuple[list[np.ndarray], list[np.ndarray], tuple[float, float]]:
    root = ET.parse(net_path).getroot()
    offset = tuple(float(value) for value in root.find("location").get("netOffset").split(","))
    normal, internal = [], []
    for edge in root.findall("edge"):
        target = internal if edge.get("function") == "internal" else normal
        for lane in edge.findall("lane"):
            raw = lane.get("shape", "").split()
            if len(raw) >= 2:
                target.append(np.asarray([[float(v) for v in point.split(",")[:2]] for point in raw]))
    return normal, internal, offset


def official_onramp_boundaries(osm_path: Path, offset: tuple[float, float]) -> list[np.ndarray]:
    root = ET.parse(osm_path).getroot()
    nodes = {node.get("id"): (float(node.get("lon")), float(node.get("lat"))) for node in root.findall("node")}
    ways = {way.get("id"): [node.get("ref") for node in way.findall("nd")] for way in root.findall("way")}
    boundaries = []
    for relation in root.findall("relation"):
        tags = {tag.get("k"): tag.get("v") for tag in relation.findall("tag")}
        if tags.get("type") != "lanelet" or tags.get("onramp") != "yes":
            continue
        for member in relation.findall("member"):
            if member.get("type") != "way" or member.get("role") not in {"left", "right"}:
                continue
            refs = ways.get(member.get("ref"), [])
            points = []
            for ref in refs:
                if ref in nodes:
                    x, y = utm32_xy(*nodes[ref])
                    points.append((x + offset[0], y + offset[1]))
            if len(points) >= 2:
                boundaries.append(np.asarray(points))
    return boundaries


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制官方 Lanelet2 语义定义的 exiD 匝道")
    parser.add_argument("--map-dir", required=True, type=Path)
    parser.add_argument("--lanelet-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=180)
    for loc, ax in enumerate(axes.flat[:7]):
        normal, internal, offset = sumo_lanes(args.map_dir / f"exid_loc{loc}_orig.net.xml")
        ramps = official_onramp_boundaries(args.lanelet_dir / f"location{loc}.osm", offset)
        for shape in normal:
            ax.plot(shape[:, 0], shape[:, 1], color="#d8dde2", linewidth=0.55, zorder=1)
        for shape in internal:
            ax.plot(shape[:, 0], shape[:, 1], color="#a6adb5", linewidth=0.4, linestyle="--", zorder=2)
        for shape in ramps:
            ax.plot(shape[:, 0], shape[:, 1], color="#137bb6", linewidth=1.2, alpha=0.9, zorder=3)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"loc{loc} | official onramp lanelets: {len(ramps) // 2}", fontsize=9)
        ax.axis("off")
    axes.flat[7].axis("off")
    fig.suptitle("Official exiD Lanelet2 semantics: blue = lanelet tag onramp=yes; dashed gray = SUMO internal connector", fontsize=12)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(args.output)


if __name__ == "__main__":
    main()
