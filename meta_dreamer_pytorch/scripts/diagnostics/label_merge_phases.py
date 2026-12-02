"""Label merge-zone entry, auxiliary-lane drop and mainline completion.

This is a conservative topology-guided labeler for the small review set.  A
lane drop is detected only when a vehicle's matched lane has no successor but
a sibling lane on the same edge continues downstream.  The final merge is the
first sustained departure from that disappearing auxiliary-lane chain.
"""
from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def parse_net(path: Path):
    root = ET.parse(path).getroot()
    starts, ends, segment_lanes, segment_edges = [], [], [], []
    lane_shapes, lane_edge, normal_lanes = {}, {}, set()
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        edge_id = edge.get("id", "")
        for lane in edge.findall("lane"):
            lane_id = lane.get("id", "")
            tokens = lane.get("shape", "").split()
            if len(tokens) < 2:
                continue
            shape = np.asarray([[float(v) for v in item.split(",")[:2]] for item in tokens], dtype=np.float64)
            lane_shapes[lane_id] = shape; lane_edge[lane_id] = edge_id; normal_lanes.add(lane_id)
            starts.extend(shape[:-1]); ends.extend(shape[1:])
            segment_lanes.extend([lane_id] * (len(shape) - 1)); segment_edges.extend([edge_id] * (len(shape) - 1))
    successors: dict[str, set[str]] = {lane: set() for lane in normal_lanes}
    for con in root.findall("connection"):
        source, target = con.get("from"), con.get("to")
        src_idx, dst_idx = con.get("fromLane"), con.get("toLane")
        if source is None or target is None or src_idx is None or dst_idx is None:
            continue
        source_lane, target_lane = f"{source}_{src_idx}", f"{target}_{dst_idx}"
        if source_lane in normal_lanes and target_lane in normal_lanes:
            successors[source_lane].add(target_lane)
    return (np.asarray(starts), np.asarray(ends), segment_lanes, segment_edges,
            lane_shapes, lane_edge, normal_lanes, successors)


def match(points, starts, ends, lanes, edges):
    vector = ends - starts; denom = np.sum(vector * vector, axis=1)
    out_lanes, out_edges, out_dist = [], [], []
    for point in points:
        ratio = np.clip(np.sum((point - starts) * vector, axis=1) / denom, 0.0, 1.0)
        dist2 = np.sum((point - (starts + ratio[:, None] * vector)) ** 2, axis=1)
        k = int(np.argmin(dist2)); out_lanes.append(lanes[k]); out_edges.append(edges[k]); out_dist.append(float(np.sqrt(dist2[k])))
    return out_lanes, out_edges, np.asarray(out_dist)


def auxiliary_chain(entry_lane: str, lane_shapes, lane_edge, normal_lanes, successors, max_hops=12):
    """Follow entry lane until it is the disappearing lane at a lane drop."""
    chain, visited = [entry_lane], {entry_lane}
    current = entry_lane
    for _ in range(max_hops):
        next_lanes = sorted(successors.get(current, set()))
        if not next_lanes:
            edge = lane_edge.get(current, "")
            siblings = [lane for lane in normal_lanes if lane_edge.get(lane) == edge]
            if any(successors.get(lane) for lane in siblings if lane != current):
                shape = lane_shapes[current]
                return chain, current, shape[-1]
            return chain, None, None
        # For a lane's natural continuation, choose the successor retaining
        # the closest numeric lane index; branch choices are not merge labels.
        current_idx = int(current.rsplit("_", 1)[-1])
        next_lane = min(next_lanes, key=lambda lane: abs(int(lane.rsplit("_", 1)[-1]) - current_idx))
        if next_lane in visited:
            break
        chain.append(next_lane); visited.add(next_lane); current = next_lane
    return chain, None, None


def lanes_reaching_past_drop(dropped_lane: str, lane_edge, normal_lanes, successors, predecessors, max_hops=12):
    """Return lanes that can reach a lane surviving after this physical drop.

    A lateral move away from one disappearing lane is not necessarily a merge:
    adjacent lanes can disappear at the same downstream edge.  The vehicle is
    on the through mainline only if its lane has a directed path to a sibling
    which itself continues *past* the drop edge.
    """
    drop_edge = lane_edge[dropped_lane]
    surviving = {
        lane for lane in normal_lanes
        if lane_edge.get(lane) == drop_edge and successors.get(lane)
    }
    if not surviving:
        return set()
    reachable = set(surviving)
    frontier = set(surviving)
    for _ in range(max_hops):
        upstream = {pred for lane in frontier for pred in predecessors.get(lane, set())}
        upstream -= reachable
        if not upstream:
            break
        reachable.update(upstream)
        frontier = upstream
    return reachable


def main() -> None:
    parser = argparse.ArgumentParser(description="给汇入样本生成进入区/缩减点/完成点标签")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--auto-labels", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--mainline-lane-rules", type=Path, default=None,
                        help="optional manual per-route semantic mainline-lane overrides")
    parser.add_argument("--route-exclusion-rules", type=Path, default=None,
                        help="optional user-confirmed downstream-route exclusions; matching samples are omitted")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stable-frames", type=int, default=25)
    parser.add_argument("--max-distance-m", type=float, default=2.5)
    args = parser.parse_args()
    records = json.loads((args.data_root / "extraction_index.json").read_text(encoding="utf-8"))["samples"]
    automatic = {item["sample_id"]: item for item in json.loads(args.auto_labels.read_text(encoding="utf-8"))["samples"]}
    mainline_rules = json.loads(args.mainline_lane_rules.read_text(encoding="utf-8")) if args.mainline_lane_rules else {"locations": {}}
    exclusion_rules = json.loads(args.route_exclusion_rules.read_text(encoding="utf-8")) if args.route_exclusion_rules else {"locations": {}}
    nets = {}; labelled = []
    for item in records:
        loc = int(item["location_id"])
        if loc not in nets: nets[loc] = parse_net(args.map_dir / f"exid_loc{loc}_orig.net.xml")
        starts, ends, segment_lanes, segment_edges, lane_shapes, lane_edge, normal_lanes, successors = nets[loc]
        predecessors = {lane: set() for lane in normal_lanes}
        for source, targets in successors.items():
            for target in targets:
                predecessors[target].add(source)
        auto = automatic[item["sample_id"]]
        with np.load(args.data_root / item["data_path"], allow_pickle=False) as data:
            frames = data["frame"].astype(int)
            xy = np.column_stack((data["xCenter"], data["yCenter"]))
        lanes, _, distance = match(xy, starts, ends, segment_lanes, segment_edges)
        route_exclusion = next((
            rule for rule in exclusion_rules.get("locations", {}).get(str(loc), [])
            if item.get("start_lane_id") in set(rule.get("start_lanes", []))
            and any(lane in set(rule.get("forbidden_downstream_lanes", [])) for lane in lanes)
        ), None)
        if route_exclusion is not None:
            # A user-confirmed downstream off-ramp path is out of scope for
            # ramp-to-mainline modelling.  Do not give it a phase label:
            # omission keeps it out of all final data, training and review
            # manifests while preserving the immutable raw source elsewhere.
            continue
        first_entry = auto.get("first_outer_mainroad_frame")
        entry_idx = int(np.flatnonzero(frames == first_entry)[0]) if first_entry is not None and np.any(frames == first_entry) else None
        # Some valid episodes begin already on a manually reviewed auxiliary
        # lane (or enter the target road through a map-omitted connector), so
        # the coarse endpoint detector has no first target-main-edge anchor.
        # Recover only from explicit route rules; never infer a new corridor
        # from arbitrary nearest-lane matches.
        fallback_override = None
        if entry_idx is None:
            candidates = []
            for rule in mainline_rules.get("locations", {}).get(str(loc), []):
                accepted = set(rule.get("entry_lanes", []))
                matched = [i for i, lane in enumerate(lanes) if lane in accepted]
                if matched:
                    candidates.append((matched[0], rule))
            if candidates:
                entry_idx, fallback_override = min(candidates, key=lambda pair: pair[0])
        phase = "review_no_merge_zone_entry"; chain=[]; through_lanes=set(); dropped_lane=None; drop_xy=None; cross_idx=None; stable_idx=None; terminal_transition_frame=None; terminal_mainline_arrival_frame=None; completion_type="unresolved"
        if entry_idx is not None:
            entry_lane = lanes[entry_idx]
            chain, dropped_lane, drop_xy = auxiliary_chain(entry_lane, lane_shapes, lane_edge, normal_lanes, successors)
            if dropped_lane is None:
                # This target lane is already a through lane (or leaves map),
                # so merge-zone entry and mainline completion coincide.
                cross_idx = entry_idx; stable_idx = min(len(frames) - 1, entry_idx + args.stable_frames - 1)
                phase = "direct_mainline_entry"
                completion_type = "direct_mainline"
            else:
                override = fallback_override or next((rule for rule in mainline_rules.get("locations", {}).get(str(loc), [])
                                 if entry_lane in rule.get("entry_lanes", [])), None)
                if override:
                    through_lanes = set(override["mainline_lanes"])
                    completion_rule = f"manual:{override['name']}"
                    # A route-specific semantic audit can explicitly retain a
                    # larger tolerance where a mapped continuation is known
                    # to be offset from the measured exiD centreline.  This
                    # is never applied to topology-only fallback routes.
                    mainline_distance_limit = float(override.get("mainline_max_match_distance_m", args.max_distance_m))
                else:
                    through_lanes = lanes_reaching_past_drop(
                        dropped_lane, lane_edge, normal_lanes, successors, predecessors
                    )
                    completion_rule = "topology:reaches_past_lane_drop"
                    mainline_distance_limit = args.max_distance_m
                # Store physical entry separately from verification.  This is
                # essential at a map boundary: a vehicle may have visibly
                # entered a manually verified mainline lane, while its
                # remaining observation is shorter than the 1 s stability
                # threshold.  Such a sample is retained as a censored review,
                # never silently promoted to a completed label.
                first_through_idx = next(
                    (i for i in range(entry_idx + 1, len(frames)) if lanes[i] in through_lanes),
                    None,
                ) if override else None
                for candidate in range(entry_idx + 1, len(frames) - args.stable_frames + 1):
                    if lanes[candidate] not in through_lanes or distance[candidate] > mainline_distance_limit:
                        continue
                    stop = candidate + args.stable_frames
                    if all(lanes[k] in through_lanes and distance[k] <= mainline_distance_limit for k in range(candidate, stop)):
                        cross_idx, stable_idx, phase = candidate, stop - 1, "auxiliary_to_mainline_completed"
                        completion_type = "lateral_or_topological_mainline"
                        break
                if override and first_through_idx is not None:
                    if cross_idx is None:
                        cross_idx = first_through_idx
                        phase = "review_mainline_entry_observed_censored"
                        completion_type = "mainline_entry_censored"
                    else:
                        cross_idx = first_through_idx
                if (stable_idx is not None and cross_idx is not None and override and
                        lanes[cross_idx] in set(override.get("terminal_transition_lanes", []))):
                    # The receiving lane is semantically mainline, but SUMO
                    # omits the physical connector.  Completion is the last
                    # map-close point on the dedicated ramp lane, i.e. entry
                    # to this terminal transition, not the later re-match to
                    # the receiving lane.
                    terminal_mainline_arrival_frame = int(frames[cross_idx])
                    last_ramp = [i for i in range(entry_idx, cross_idx + 1)
                                 if lanes[i] in chain and distance[i] <= args.max_distance_m]
                    cross_idx = last_ramp[-1] if last_ramp else entry_idx
                    terminal_transition_frame = int(frames[cross_idx])
                    phase = "terminal_connector_merge_completed"
                    completion_type = "terminal_connector"
                if cross_idx is None:
                    if terminal_transition_frame is None:
                        phase = "review_no_mainline_cross_observed"
            if dropped_lane is None:
                completion_rule = "direct_mainline_entry"
        else:
            completion_rule = "no_corridor_entry"
        labelled.append({
            **item, "phase_label": phase,
            "merge_zone_entry_frame": int(frames[entry_idx]) if entry_idx is not None else None,
            "merge_zone_entry_lane": lanes[entry_idx] if entry_idx is not None else None,
            "auxiliary_lane_chain": chain,
            "through_lanes_reaching_past_drop": sorted(through_lanes),
            "completion_rule": completion_rule,
            "completion_type": completion_type,
            "lane_drop_lane": dropped_lane,
            "lane_drop_xy": [round(float(drop_xy[0]), 3), round(float(drop_xy[1]), 3)] if drop_xy is not None else None,
            "mainline_cross_frame": int(frames[cross_idx]) if cross_idx is not None else None,
            "mainline_stable_frame": int(frames[stable_idx]) if stable_idx is not None else None,
            "terminal_transition_frame": terminal_transition_frame,
            "terminal_mainline_arrival_frame": terminal_mainline_arrival_frame,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema_version": 4,
        "definition": {
            "corridor_entry": "purple: first map-matched frame on the configured outer merge/auxiliary lane",
            "fixed_corridor": "the topology-defined auxiliary-lane chain beginning at corridor_entry",
            "lane_drop": "yellow: end of a disappearing auxiliary lane; a physical deadline, not the completion label",
            "merge_completion": "green: verified entry to a route-specific mainline lane, sustained map-close for >=1 s; a separately named censored review retains observed mainline entry when the recording ends before verification",
        },
        "samples": labelled,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = ["sample_id", "location_id", "recording_id", "track_id", "start_lane_id", "phase_label", "merge_zone_entry_frame", "merge_zone_entry_lane", "lane_drop_lane", "mainline_cross_frame", "mainline_stable_frame"]
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows([{field: item.get(field, "") for field in columns} for item in labelled])
    summary = {}
    for item in labelled: summary[item["phase_label"]] = summary.get(item["phase_label"], 0) + 1
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
