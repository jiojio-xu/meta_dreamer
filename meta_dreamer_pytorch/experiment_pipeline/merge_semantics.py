"""Shared Lanelet2 semantic resolver for exiD ramp-to-mainline episodes.

The resolver deliberately works in the centred map coordinate system used by
MetaDrive scenario maps.  A live rollout must subtract its per-reset runtime
translation before calling :meth:`classify_world`; this keeps offline audits,
PID diagnostics and future learned-policy evaluation on one definition.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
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
    hit = False
    for current, previous in zip(polygon, np.roll(polygon, 1, axis=0)):
        if (current[1] > y) != (previous[1] > y):
            crossing = (previous[0] - current[0]) * (y - current[1]) / (previous[1] - current[1]) + current[0]
            if x < crossing:
                hit = not hit
    return hit


def _semantic(tags: dict[str, str]) -> str:
    if tags.get("onramp") == "yes":
        return "ramp"
    return "mainline" if tags.get("subtype") == "highway" else "corridor"


@dataclass(frozen=True)
class MapSemanticResolver:
    """Classify centred-map points as ramp, corridor, mainline or unknown."""

    polygons: tuple[tuple[str, np.ndarray], ...]

    @classmethod
    def from_files(cls, lanelet_osm: Path, sumo_net: Path) -> "MapSemanticResolver":
        root, net_root = ET.parse(lanelet_osm).getroot(), ET.parse(sumo_net).getroot()
        location = net_root.find("location")
        if location is None:
            raise ValueError(f"SUMO net has no location element: {sumo_net}")
        net_offset = tuple(float(v) for v in location.get("netOffset").split(","))
        xmin, ymin, xmax, ymax = (float(v) for v in location.get("convBoundary").split(","))
        map_centre_offset = np.asarray((-(xmax + xmin) / 2.0, -(ymax + ymin) / 2.0))
        nodes = {node.get("id"): (float(node.get("lon")), float(node.get("lat"))) for node in root.findall("node")}
        ways = {way.get("id"): [nd.get("ref") for nd in way.findall("nd")] for way in root.findall("way")}
        shapes: list[tuple[str, np.ndarray]] = []
        for relation in root.findall("relation"):
            tags = {tag.get("k"): tag.get("v") for tag in relation.findall("tag")}
            if tags.get("type") != "lanelet":
                continue
            boundaries = {member.get("role"): member.get("ref") for member in relation.findall("member")
                          if member.get("type") == "way" and member.get("role") in {"left", "right"}}
            if not boundaries.get("left") or not boundaries.get("right"):
                continue
            def project(refs: list[str]) -> np.ndarray:
                return np.asarray([
                    (_utm32_xy(*nodes[ref])[0] + net_offset[0] + map_centre_offset[0],
                     _utm32_xy(*nodes[ref])[1] + net_offset[1] + map_centre_offset[1])
                    for ref in refs if ref in nodes
                ])
            left, right = project(ways.get(boundaries["left"], [])), project(ways.get(boundaries["right"], []))
            if len(left) >= 2 and len(right) >= 2:
                shapes.append((_semantic(tags), np.vstack((left, right[::-1]))))
        if not shapes:
            raise ValueError(f"No valid Lanelet polygons: {lanelet_osm}")
        return cls(tuple(shapes))

    def classify(self, map_position: np.ndarray) -> str:
        labels = {label for label, polygon in self.polygons if _inside(np.asarray(map_position, dtype=np.float64), polygon)}
        if labels == {"mainline"}:
            return "mainline"
        if labels == {"ramp"}:
            return "ramp"
        return "corridor" if labels else "unknown"

    def classify_world(self, world_position: np.ndarray, runtime_translation: np.ndarray) -> str:
        """Classify a live ScenarioEnv point after undoing its reset translation."""
        return self.classify(np.asarray(world_position, dtype=np.float64) - np.asarray(runtime_translation, dtype=np.float64))
