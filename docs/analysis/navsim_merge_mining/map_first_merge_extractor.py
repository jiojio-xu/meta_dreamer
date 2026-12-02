#!/usr/bin/env python3
import argparse
import csv
import json
import os
import pickle
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
from shapely import wkb
import math


CITY_VERSION = {
    "sg-one-north": "9.17.1964",
    "us-ma-boston": "9.12.1817",
    "us-nv-las-vegas-strip": "9.15.1915",
    "us-pa-pittsburgh-hazelwood": "9.17.1937",
}


@dataclass
class MergeSegment:
    city: str
    target_lane_group_fid: int
    incoming_count: int
    connector_fids: List[int]
    source_lane_group_fids: List[int]
    merge_type: str
    score: float


def gpkg_blob_to_shapely(geom_blob: bytes):
    """Convert GeoPackage geometry blob to shapely geometry."""
    if geom_blob is None:
        return None
    if len(geom_blob) < 8:
        return None
    if geom_blob[0:2] != b"GP":
        # Some tables may already store plain WKB.
        return wkb.loads(geom_blob)
    flags = geom_blob[3]
    envelope_code = (flags >> 1) & 0b111
    envelope_size = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get(envelope_code, 0)
    header_size = 8 + envelope_size
    if len(geom_blob) <= header_size:
        return None
    return wkb.loads(geom_blob[header_size:])


def _heading_from_linestring(g):
    if g is None:
        return None
    if g.geom_type == "LineString":
        coords = list(g.coords)
        if len(coords) < 2:
            return None
        x0, y0 = coords[-2]
        x1, y1 = coords[-1]
        return math.atan2(y1 - y0, x1 - x0)
    if g.geom_type == "MultiLineString" and len(g.geoms) > 0:
        return _heading_from_linestring(g.geoms[0])
    return None


def _angle_diff_abs(a, b):
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(d)


def detect_merge_segments(gpkg_path: str, city: str, min_incoming: int = 2) -> List[MergeSegment]:
    conn = sqlite3.connect(gpkg_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT from_lane_group_fid, to_lane_group_fid, fid, intersection_fid, geom FROM lane_group_connectors "
        "WHERE from_lane_group_fid IS NOT NULL AND to_lane_group_fid IS NOT NULL"
    )
    incoming: Dict[int, List[Tuple[int, int, int, object]]] = defaultdict(list)
    for src, dst, cid, inter_id, geom_blob in cur.fetchall():
        incoming[int(dst)].append((int(src), int(cid), int(inter_id), gpkg_blob_to_shapely(geom_blob)))

    # lane_group -> avg speed limit from lanes
    cur.execute("SELECT lane_group_fid, speed_limit_mps FROM lanes_polygons WHERE lane_group_fid IS NOT NULL")
    speed_buf: Dict[int, List[float]] = defaultdict(list)
    lane_count_buf: Dict[int, Set[int]] = defaultdict(set)
    for lg, s in cur.fetchall():
        if s is not None:
            speed_buf[int(lg)].append(float(s))
    lg_speed = {k: (sum(v) / len(v)) for k, v in speed_buf.items() if v}
    cur.execute("SELECT lane_group_fid, lane_fid FROM lanes_polygons WHERE lane_group_fid IS NOT NULL AND lane_fid IS NOT NULL")
    for lg, lf in cur.fetchall():
        lane_count_buf[int(lg)].add(int(lf))
    lg_lane_count = {k: len(v) for k, v in lane_count_buf.items() if v}

    # connector turn types
    cur.execute("SELECT lane_group_connector_fid, turn_type_fid FROM lane_connectors WHERE lane_group_connector_fid IS NOT NULL")
    turn_by_lgc: Dict[int, List[int]] = defaultdict(list)
    for lgc, tt in cur.fetchall():
        if tt is not None:
            turn_by_lgc[int(lgc)].append(int(tt))

    # intersection complexity
    cur.execute("SELECT intersection_fid, COUNT(*) FROM lane_group_connectors GROUP BY intersection_fid")
    inter_size = {int(i): int(c) for i, c in cur.fetchall()}
    conn.close()

    merges: List[MergeSegment] = []
    for dst, edges in incoming.items():
        src_set = sorted({src for src, _, _, _ in edges})
        conn_set = sorted({cid for _, cid, _, _ in edges})
        if len(src_set) < min_incoming:
            continue
        if len(src_set) > 3:
            # Avoid large intersection fan-in.
            continue

        # Use the first intersection id (all usually same for one target).
        inter_id = edges[0][2]
        if inter_size.get(inter_id, 999) > 6:
            continue

        # Require mostly straight connectors (turn_type_fid==0)
        turns = []
        for cid in conn_set:
            turns.extend(turn_by_lgc.get(cid, []))
        if turns:
            straight_ratio = sum(1 for t in turns if t == 0) / len(turns)
            if straight_ratio < 0.45:
                continue

        # Geometric direction consistency (remove crossing-style intersections).
        headings = []
        for _, _, _, g in edges:
            h = _heading_from_linestring(g)
            if h is not None:
                headings.append(h)
        if len(headings) >= 2:
            spread = max(_angle_diff_abs(h1, h2) for h1 in headings for h2 in headings)
            if spread > math.radians(55):
                continue
        else:
            spread = math.radians(180)

        target_speed = lg_speed.get(dst, None)
        src_speeds = [lg_speed[s] for s in src_set if s in lg_speed]
        if target_speed is None or not src_speeds:
            continue
        target_lane_count = lg_lane_count.get(dst, None)
        src_lane_counts = [lg_lane_count.get(s, 0) for s in src_set]
        if target_lane_count is None or any(x <= 0 for x in src_lane_counts):
            continue

        # Hard gate: do not keep lane-increase topology.
        # Merge/reduction should not increase drivable lane count.
        if target_lane_count > sum(src_lane_counts):
            continue
        if target_lane_count > max(src_lane_counts):
            # Usually indicates expansion after branching.
            continue

        # Two classes:
        # 1) ramp_merge: low-speed source merges into higher-speed target.
        ramp_merge = (
            min(src_speeds) <= 11.5
            and target_speed >= 12.5
            and (target_speed - min(src_speeds) >= 1.5)
            and target_lane_count <= max(src_lane_counts)
        )
        # 2) lane_reduction: two similar-speed upstream lane groups compress to one downstream group.
        lane_reduction = (
            len(src_set) == 2
            and abs(src_speeds[0] - src_speeds[-1]) <= 2.0
            and abs(target_speed - (sum(src_speeds) / len(src_speeds))) <= 2.0
            and target_lane_count < sum(src_lane_counts)
        )

        if not (ramp_merge or lane_reduction):
            continue

        merge_type = "ramp_merge" if ramp_merge else "lane_reduction"
        score = (0.7 if ramp_merge else 0.5) + (0.2 if len(src_set) == 2 else 0.0) + (0.1 * (1.0 - min(1.0, spread / math.radians(55))))
        merges.append(
            MergeSegment(
                city=city,
                target_lane_group_fid=dst,
                incoming_count=len(src_set),
                connector_fids=conn_set,
                source_lane_group_fids=src_set,
                merge_type=merge_type,
                score=score,
            )
        )
    merges.sort(key=lambda x: (-x.score, -x.incoming_count, x.target_lane_group_fid))
    return merges


def _first_idx_hit(rb_seq: List[Set[str]], id_set: Set[str]) -> Optional[int]:
    for i, rb in enumerate(rb_seq):
        if rb & id_set:
            return i
    return None


def match_scenes_with_merge_segments(
    logs_root: str,
    merge_segments_by_city: Dict[str, List[MergeSegment]],
    merge_roadblock_ids_by_city: Dict[str, Set[str]],
    require_right_left: bool,
    enforce_direction: bool,
) -> List[dict]:
    rows: List[dict] = []
    for fn in sorted(os.listdir(logs_root)):
        if not fn.endswith(".pkl"):
            continue
        pkl_path = os.path.join(logs_root, fn)
        with open(pkl_path, "rb") as f:
            frames = pickle.load(f)
        if not frames:
            continue
        city = frames[0].get("map_location")
        valid_rb = merge_roadblock_ids_by_city.get(city, set())
        if not valid_rb:
            continue

        seen_rb: Set[str] = set()
        rb_seq: List[Set[str]] = []
        seq_cmd: List[Tuple[int, ...]] = []
        for fr in frames:
            rb = set(fr.get("roadblock_ids", []) or [])
            seen_rb.update(rb)
            rb_seq.append(rb)
            seq_cmd.append(tuple(int(x) for x in fr.get("driving_command", [])))

        hit = sorted(seen_rb & valid_rb)
        if not hit:
            continue
        has_right = (0, 0, 1, 0) in seq_cmd
        has_left = (1, 0, 0, 0) in seq_cmd
        if require_right_left and not (has_right and has_left):
            continue

        # Direction-aware matching: keep only source -> connector -> target.
        best_match = None
        if enforce_direction:
            for seg in merge_segments_by_city.get(city, []):
                src_ids = {str(x) for x in seg.source_lane_group_fids}
                conn_ids = {str(x) for x in seg.connector_fids}
                tgt_ids = {str(seg.target_lane_group_fid)}
                i_src = _first_idx_hit(rb_seq, src_ids)
                i_conn = _first_idx_hit(rb_seq, conn_ids)
                i_tgt = _first_idx_hit(rb_seq, tgt_ids)
                if i_src is None or i_conn is None or i_tgt is None:
                    continue
                # Strict travel direction for merge / lane reduction.
                if not (i_src < i_conn < i_tgt):
                    continue
                # Avoid ultra-loose matches.
                if i_tgt - i_src > 320:
                    continue
                score = (1.0 / (1 + i_tgt - i_src)) + 0.2 * seg.score
                if best_match is None or score > best_match["score"]:
                    best_match = {
                        "target_lane_group_fid": seg.target_lane_group_fid,
                        "merge_type": seg.merge_type,
                        "source_first_idx": i_src,
                        "connector_first_idx": i_conn,
                        "target_first_idx": i_tgt,
                        "score": score,
                    }
            if best_match is None:
                continue

        rep_idx = best_match["target_first_idx"] if best_match else 0
        rep_cam_path = ""
        if 0 <= rep_idx < len(frames):
            rep_cam_path = frames[rep_idx].get("cams", {}).get("CAM_F0", {}).get("data_path", "")

        rows.append(
            {
                "scene_name": fn[:-4],
                "city": city,
                "hit_merge_roadblock_count": len(hit),
                "hit_merge_roadblock_ids": hit,
                "has_right": has_right,
                "has_left": has_left,
                "frame_count": len(frames),
                "direction_validated": bool(best_match) if enforce_direction else None,
                "best_segment_match": best_match,
                "representative_frame_idx": rep_idx,
                "representative_cam_f0_path": rep_cam_path,
            }
        )
    return rows


def _fetch_geoms_for_fids(conn: sqlite3.Connection, table: str, fids: Iterable[int]) -> Dict[int, object]:
    fids = sorted(set(int(x) for x in fids))
    if not fids:
        return {}
    placeholders = ",".join("?" for _ in fids)
    q = f"SELECT fid, geom FROM {table} WHERE fid IN ({placeholders})"
    cur = conn.cursor()
    cur.execute(q, fids)
    out = {}
    for fid, blob in cur.fetchall():
        g = gpkg_blob_to_shapely(blob)
        if g is not None:
            out[int(fid)] = g
    return out


def _fetch_lane_polygons_by_lane_groups(conn: sqlite3.Connection, lane_group_fids: Iterable[int]):
    lane_group_fids = sorted(set(int(x) for x in lane_group_fids))
    if not lane_group_fids:
        return []
    placeholders = ",".join("?" for _ in lane_group_fids)
    q = (
        "SELECT lane_fid, lane_group_fid, geom FROM lanes_polygons "
        f"WHERE lane_group_fid IN ({placeholders})"
    )
    cur = conn.cursor()
    cur.execute(q, lane_group_fids)
    out = []
    for lane_fid, lg_fid, blob in cur.fetchall():
        geom = gpkg_blob_to_shapely(blob)
        if geom is None:
            continue
        out.append((int(lane_fid), int(lg_fid), geom))
    return out


def visualize_merge_segments(
    maps_root: str,
    merge_segments_by_city: Dict[str, List[MergeSegment]],
    out_png: str,
    top_k_per_city: int = 40,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.ravel()
    cities = list(CITY_VERSION.keys())

    for i, city in enumerate(cities):
        ax = axes[i]
        ver = CITY_VERSION[city]
        gpkg_path = os.path.join(maps_root, city, ver, "map.gpkg")
        segments = merge_segments_by_city.get(city, [])[:top_k_per_city]
        if not segments:
            ax.set_title(f"{city}: no merge segments")
            ax.axis("off")
            continue

        conn = sqlite3.connect(gpkg_path)
        target_fids = [s.target_lane_group_fid for s in segments]
        connector_fids = [fid for s in segments for fid in s.connector_fids]
        source_fids = [fid for s in segments for fid in s.source_lane_group_fids]

        target_geoms = _fetch_geoms_for_fids(conn, "lane_groups_polygons", target_fids)
        connector_geoms = _fetch_geoms_for_fids(conn, "lane_group_connectors", connector_fids)
        source_geoms = _fetch_geoms_for_fids(conn, "lane_groups_polygons", source_fids)
        conn.close()

        for g in source_geoms.values():
            x, y = g.exterior.xy
            ax.fill(x, y, color="#c7d2fe", alpha=0.12, linewidth=0)
        for g in target_geoms.values():
            x, y = g.exterior.xy
            ax.fill(x, y, color="#f59e0b", alpha=0.35, linewidth=0)
        for g in connector_geoms.values():
            if g.geom_type == "LineString":
                x, y = g.xy
                ax.plot(x, y, color="#ef4444", linewidth=0.8, alpha=0.8)
            elif g.geom_type == "MultiLineString":
                for line in g.geoms:
                    x, y = line.xy
                    ax.plot(x, y, color="#ef4444", linewidth=0.8, alpha=0.8)
            elif hasattr(g, "exterior"):
                x, y = g.exterior.xy
                ax.plot(x, y, color="#ef4444", linewidth=0.6, alpha=0.8)

        ax.set_title(f"{city} | merge targets={len(segments)} (top {top_k_per_city})")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle("Map-First Merge Segment Visualization", fontsize=15)
    handles = [
        plt.Line2D([0], [0], color="#c7d2fe", lw=8, alpha=0.45, label="source lane_group"),
        plt.Line2D([0], [0], color="#f59e0b", lw=8, alpha=0.55, label="merge target lane_group"),
        plt.Line2D([0], [0], color="#ef4444", lw=1.2, alpha=0.9, label="lane_group_connector"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def visualize_merge_segments_individual(
    maps_root: str,
    merge_segments_by_city: Dict[str, List[MergeSegment]],
    out_dir: str,
    per_city_limit: Optional[int] = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    total = 0

    for city, segments in merge_segments_by_city.items():
        city_dir = os.path.join(out_dir, city)
        os.makedirs(city_dir, exist_ok=True)
        if per_city_limit is not None:
            segments = segments[:per_city_limit]
        if not segments:
            continue

        ver = CITY_VERSION[city]
        gpkg_path = os.path.join(maps_root, city, ver, "map.gpkg")
        conn = sqlite3.connect(gpkg_path)

        for idx, seg in enumerate(segments):
            fig, ax = plt.subplots(figsize=(8, 8))

            src_lg_geoms = _fetch_geoms_for_fids(conn, "lane_groups_polygons", seg.source_lane_group_fids)
            tgt_lg_geoms = _fetch_geoms_for_fids(conn, "lane_groups_polygons", [seg.target_lane_group_fid])
            conn_geoms = _fetch_geoms_for_fids(conn, "lane_group_connectors", seg.connector_fids)
            lane_rows = _fetch_lane_polygons_by_lane_groups(
                conn, list(seg.source_lane_group_fids) + [seg.target_lane_group_fid]
            )

            # Draw lane polygons first for context and annotate lane_fid.
            for lane_fid, lg_fid, geom in lane_rows:
                if geom.geom_type == "Polygon":
                    x, y = geom.exterior.xy
                    ax.fill(x, y, color="#93c5fd", alpha=0.15, linewidth=0)
                    c = geom.centroid
                    ax.text(
                        c.x,
                        c.y,
                        f"L{lane_fid}",
                        fontsize=6,
                        color="#1e3a8a",
                        ha="center",
                        va="center",
                    )
                elif geom.geom_type == "MultiPolygon":
                    for poly in geom.geoms:
                        x, y = poly.exterior.xy
                        ax.fill(x, y, color="#93c5fd", alpha=0.15, linewidth=0)
                    c = geom.centroid
                    ax.text(c.x, c.y, f"L{lane_fid}", fontsize=6, color="#1e3a8a", ha="center", va="center")

            # Source lane groups.
            for fid, g in src_lg_geoms.items():
                if hasattr(g, "exterior"):
                    x, y = g.exterior.xy
                    ax.plot(x, y, color="#60a5fa", linewidth=1.2, alpha=0.9)
                    c = g.centroid
                    ax.text(c.x, c.y, f"LG{fid}", fontsize=7, color="#1d4ed8")

            # Target lane group.
            for fid, g in tgt_lg_geoms.items():
                if hasattr(g, "exterior"):
                    x, y = g.exterior.xy
                    ax.fill(x, y, color="#f59e0b", alpha=0.35, linewidth=0)
                    ax.plot(x, y, color="#b45309", linewidth=1.8, alpha=0.95)
                    c = g.centroid
                    ax.text(c.x, c.y, f"TARGET LG{fid}", fontsize=8, color="#92400e", weight="bold")

            # Connectors.
            for fid, g in conn_geoms.items():
                if g.geom_type == "LineString":
                    x, y = g.xy
                    ax.plot(x, y, color="#ef4444", linewidth=1.5, alpha=0.95)
                    c = g.centroid
                    ax.text(c.x, c.y, f"C{fid}", fontsize=7, color="#991b1b")
                elif g.geom_type == "MultiLineString":
                    for line in g.geoms:
                        x, y = line.xy
                        ax.plot(x, y, color="#ef4444", linewidth=1.5, alpha=0.95)
                    c = g.centroid
                    ax.text(c.x, c.y, f"C{fid}", fontsize=7, color="#991b1b")
                elif hasattr(g, "exterior"):
                    x, y = g.exterior.xy
                    ax.plot(x, y, color="#ef4444", linewidth=1.2, alpha=0.95)
                    c = g.centroid
                    ax.text(c.x, c.y, f"C{fid}", fontsize=7, color="#991b1b")

            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.25)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title(
                f"{city}\n{seg.merge_type} | target LG{seg.target_lane_group_fid} | incoming={seg.incoming_count}",
                fontsize=10,
            )
            legend_items = [
                plt.Line2D([0], [0], color="#60a5fa", lw=1.5, label="source lane_group boundary"),
                plt.Line2D([0], [0], color="#b45309", lw=2.0, label="target lane_group"),
                plt.Line2D([0], [0], color="#ef4444", lw=1.5, label="lane_group_connector"),
            ]
            ax.legend(handles=legend_items, loc="upper right", fontsize=8, frameon=True)
            out_png = os.path.join(
                city_dir,
                f"merge_target_{seg.target_lane_group_fid:06d}_idx_{idx:04d}.png",
            )
            plt.tight_layout()
            plt.savefig(out_png, dpi=220, bbox_inches="tight")
            plt.close(fig)
            total += 1

        conn.close()

    print(f"[viz] individual segment figures: {total} -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Map-first merge segment mining + trajectory matching for NAVSIM mini."
    )
    parser.add_argument(
        "--dataset-root",
        default="/Users/jiojio/navsim_workspace/dataset",
        help="NAVSIM dataset root containing maps/navsim_logs/sensor_blobs",
    )
    parser.add_argument(
        "--output-dir",
        default="/Users/jiojio/metadrive",
        help="Output directory for json/txt/png artifacts",
    )
    parser.add_argument("--min-incoming", type=int, default=2, help="Minimum source lane groups for merge target")
    parser.add_argument("--require-right-left", action="store_true", help="Require RIGHT+LEFT driving commands")
    parser.add_argument(
        "--disable-direction-filter",
        action="store_true",
        help="Disable source->connector->target direction validation",
    )
    parser.add_argument("--top-k-viz", type=int, default=40, help="Per-city number of segments to draw")
    parser.add_argument(
        "--per-segment-limit",
        type=int,
        default=0,
        help="Per-city max number for individual figures (0 means all)",
    )
    args = parser.parse_args()

    maps_root = os.path.join(args.dataset_root, "maps")
    logs_root = os.path.join(args.dataset_root, "navsim_logs", "mini", "mini")
    os.makedirs(args.output_dir, exist_ok=True)

    merge_segments_by_city: Dict[str, List[MergeSegment]] = {}
    merge_roadblock_ids_by_city: Dict[str, Set[str]] = {}

    for city, ver in CITY_VERSION.items():
        gpkg_path = os.path.join(maps_root, city, ver, "map.gpkg")
        if not os.path.exists(gpkg_path):
            print(f"[warn] missing map.gpkg for {city}: {gpkg_path}")
            merge_segments_by_city[city] = []
            merge_roadblock_ids_by_city[city] = set()
            continue
        segments = detect_merge_segments(gpkg_path, city, min_incoming=args.min_incoming)
        merge_segments_by_city[city] = segments
        rb_set = set()
        for s in segments:
            rb_set.add(str(s.target_lane_group_fid))
            rb_set.update(str(x) for x in s.connector_fids)
        merge_roadblock_ids_by_city[city] = rb_set
        print(f"[map] {city}: merge_targets={len(segments)} merge_rb_ids={len(rb_set)}")

    matched = match_scenes_with_merge_segments(
        logs_root=logs_root,
        merge_segments_by_city=merge_segments_by_city,
        merge_roadblock_ids_by_city=merge_roadblock_ids_by_city,
        require_right_left=args.require_right_left,
        enforce_direction=not args.disable_direction_filter,
    )
    print(f"[logs] matched scenes: {len(matched)}")

    merge_json_path = os.path.join(args.output_dir, "merge_roadblocks_by_city.json")
    match_json_path = os.path.join(args.output_dir, "merge_scene_candidates_map_first.json")
    match_txt_path = os.path.join(args.output_dir, "merge_scene_candidates_map_first.txt")
    match_csv_path = os.path.join(args.output_dir, "direction_validated_samples.csv")
    viz_png_path = os.path.join(args.output_dir, "merge_segments_map_first.png")
    per_seg_dir = os.path.join(args.output_dir, "merge_segments_individual")

    serializable = {}
    for city, segments in merge_segments_by_city.items():
        serializable[city] = [
            {
                "target_lane_group_fid": s.target_lane_group_fid,
                "incoming_count": s.incoming_count,
                "connector_fids": s.connector_fids,
                "source_lane_group_fids": s.source_lane_group_fids,
                "merge_type": s.merge_type,
                "score": round(s.score, 4),
            }
            for s in segments
        ]
    with open(merge_json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    with open(match_json_path, "w", encoding="utf-8") as f:
        json.dump(matched, f, ensure_ascii=False, indent=2)
    with open(match_txt_path, "w", encoding="utf-8") as f:
        for row in matched:
            f.write(
                f"{row['scene_name']}\t{row['city']}\t"
                f"hit={row['hit_merge_roadblock_count']}\t"
                f"right={int(row['has_right'])}\tleft={int(row['has_left'])}\t"
                f"frames={row['frame_count']}\n"
            )
    with open(match_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scene_name",
                "city",
                "merge_type",
                "target_lane_group_fid",
                "source_first_idx",
                "connector_first_idx",
                "target_first_idx",
                "representative_frame_idx",
                "cam_f0_image_name",
                "representative_cam_f0_path",
            ],
        )
        writer.writeheader()
        for row in matched:
            m = row.get("best_segment_match") or {}
            cam_path = row.get("representative_cam_f0_path", "")
            writer.writerow(
                {
                    "scene_name": row.get("scene_name", ""),
                    "city": row.get("city", ""),
                    "merge_type": m.get("merge_type", ""),
                    "target_lane_group_fid": m.get("target_lane_group_fid", ""),
                    "source_first_idx": m.get("source_first_idx", ""),
                    "connector_first_idx": m.get("connector_first_idx", ""),
                    "target_first_idx": m.get("target_first_idx", ""),
                    "representative_frame_idx": row.get("representative_frame_idx", ""),
                    "cam_f0_image_name": os.path.basename(cam_path) if cam_path else "",
                    "representative_cam_f0_path": cam_path,
                }
            )

    visualize_merge_segments(
        maps_root=maps_root,
        merge_segments_by_city=merge_segments_by_city,
        out_png=viz_png_path,
        top_k_per_city=args.top_k_viz,
    )
    visualize_merge_segments_individual(
        maps_root=maps_root,
        merge_segments_by_city=merge_segments_by_city,
        out_dir=per_seg_dir,
        per_city_limit=(None if args.per_segment_limit == 0 else args.per_segment_limit),
    )

    print(f"[out] {merge_json_path}")
    print(f"[out] {match_json_path}")
    print(f"[out] {match_txt_path}")
    print(f"[out] {match_csv_path}")
    print(f"[out] {viz_png_path}")
    print(f"[out] {per_seg_dir}")


if __name__ == "__main__":
    main()
