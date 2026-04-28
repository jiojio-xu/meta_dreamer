"""
Test spline smoothing for junction lane dividers on loc0.

Renders a side-by-side BEV comparison:
  Left  = original (no smoothing)
  Right = spline-smoothed dividers
"""
import sys, os, math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

SUMO_HOME = os.environ.get(
    "SUMO_HOME",
    "/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO/share/sumo",
)
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
os.environ["SUMO_HOME"] = SUMO_HOME

import sumolib

# Reuse helpers from plot_merge_scenes
from plot_merge_scenes import draw_road_network, _lane_polygon, C_ROAD_FILL, C_ROAD_EDGE

NET_XML = os.path.join(os.path.dirname(__file__), "exid_loc0_orig.net.xml")


def _lane_polygon_simple(shape, width):
    return _lane_polygon(shape, width)


def compute_dividers_original(net):
    """Compute lane/edge dividers without smoothing (original logic)."""
    lane_dividers = []
    edge_dividers = []
    edge_borders = []

    for edge in net.getEdges():
        func = edge.getFunction()
        if func in ["walkingarea", "crossing"]:
            continue
        if func == "internal":
            lanes = edge.getLanes()
            if len(lanes) >= 2:
                for i in range(len(lanes)):
                    shape = lanes[i].getShape()
                    if len(shape) < 2:
                        continue
                    left_side = sumolib.geomhelper.move2side(shape, -lanes[i].getWidth() / 2)
                    if i < len(lanes) - 1:
                        lane_dividers.append(np.array(left_side))
            else:
                for lane in lanes:
                    shape = lane.getShape()
                    if len(shape) < 2:
                        continue
                    left_side = sumolib.geomhelper.move2side(shape, -lane.getWidth() / 2)
                    right_side = sumolib.geomhelper.move2side(shape, lane.getWidth() / 2)
                    edge_borders.append(np.array(left_side))
                    edge_borders.append(np.array(right_side))
            continue

        lanes = edge.getLanes()
        for i in range(len(lanes)):
            shape = lanes[i].getShape()
            left_side = sumolib.geomhelper.move2side(shape, -lanes[i].getWidth() / 2)
            right_side = sumolib.geomhelper.move2side(shape, lanes[i].getWidth() / 2)
            if i == 0:
                edge_borders.append(np.array(right_side))
            if i == len(lanes) - 1:
                edge_borders.append(np.array(left_side))
            else:
                lane_dividers.append(np.array(left_side))

    for i in range(len(edge_borders) - 1):
        for j in range(i + 1, len(edge_borders)):
            bi = np.array([edge_borders[i][0], edge_borders[i][-1]])
            bj = np.array([edge_borders[j][-1], edge_borders[j][0]])
            if np.linalg.norm(bi - bj) < 1:
                edge_dividers.append(edge_borders[i])

    return lane_dividers, edge_dividers


def compute_dividers_smoothed(net):
    """Compute lane/edge dividers with spline smoothing (via RoadLaneJunctionGraph)."""
    from metadrive.utils.sumo.map_utils import RoadLaneJunctionGraph
    graph = RoadLaneJunctionGraph(NET_XML)
    return graph.lane_dividers, graph.edge_dividers


def draw_dividers(ax, lane_divs, edge_divs, lane_color, edge_color, lw=1.0):
    for d in lane_divs:
        pts = np.array(d)
        ax.plot(pts[:, 0], pts[:, 1], color=lane_color, linewidth=lw, alpha=0.8)
    for d in edge_divs:
        pts = np.array(d)
        ax.plot(pts[:, 0], pts[:, 1], color=edge_color, linewidth=lw, alpha=0.8)


def main():
    print("Loading SUMO net...")
    net = sumolib.net.readNet(NET_XML, withInternal=True, withPedestrianConnections=True)

    print("Computing original dividers...")
    orig_lane, orig_edge = compute_dividers_original(net)

    print("Computing smoothed dividers...")
    smooth_lane, smooth_edge = compute_dividers_smoothed(net)

    print(f"Original: {len(orig_lane)} lane dividers, {len(orig_edge)} edge dividers")
    print(f"Smoothed: {len(smooth_lane)} lane dividers, {len(smooth_edge)} edge dividers")

    # ── Compute bounding box of road network ──
    all_x, all_y = [], []
    for edge in net.getEdges():
        for lane in edge.getLanes():
            for x, y in lane.getShape():
                all_x.append(x)
                all_y.append(y)
    cx, cy = np.mean(all_x), np.mean(all_y)
    span = max(max(all_x) - min(all_x), max(all_y) - min(all_y))
    half = span / 2 * 1.1

    # ── Render ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 12))

    for ax, title in [(ax1, "Original"), (ax2, "Spline Smoothed")]:
        draw_road_network(ax, net)
        ax.set_title(title, fontsize=16)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.set_facecolor("#f5f5f5")

    draw_dividers(ax1, orig_lane, orig_edge, "#666666", "#b0b050", lw=0.8)
    draw_dividers(ax2, smooth_lane, smooth_edge, "#2ca02c", "#d62728", lw=1.0)

    # Also overlay smoothed on left in lighter color for comparison
    draw_dividers(ax1, smooth_lane, smooth_edge, "#2ca02c", "#d62728", lw=0.5)
    ax1.legend(["original", "smoothed (overlay)"], fontsize=8, loc="upper right")

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "spline_smoothing_loc0_compare.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close()

    # ── Zoom into a merge area ──
    # Find a junction that connects ramp to highway
    merge_junctions = []
    for j in net.getNodes():
        inc = [e.getID() for e in j.getIncoming() if e.getFunction() != "internal"]
        # Heuristic: junction with edges from different "road groups" is a merge
        if len(inc) >= 3:
            shape = j.getShape()
            if shape and len(shape) >= 4:
                merge_junctions.append(j)

    if merge_junctions:
        j = merge_junctions[0]
        shape = j.getShape()
        jx = np.mean([p[0] for p in shape])
        jy = np.mean([p[1] for p in shape])
        zoom = 80

        fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(20, 10))
        for ax, title in [(ax3, f"Original — Junction {j.getID()}"),
                          (ax4, f"Smoothed — Junction {j.getID()}")]:
            draw_road_network(ax, net)
            ax.set_title(title, fontsize=14)
            ax.set_xlim(jx - zoom, jx + zoom)
            ax.set_ylim(jy - zoom, jy + zoom)
            ax.set_aspect("equal")
            ax.set_facecolor("#f5f5f5")
            # Highlight junction
            jxs = [p[0] for p in shape] + [shape[0][0]]
            jys = [p[1] for p in shape] + [shape[0][1]]
            ax.fill(jxs, jys, color="orange", alpha=0.15)

        draw_dividers(ax3, orig_lane, orig_edge, "#666666", "#b0b050", lw=1.2)
        draw_dividers(ax4, smooth_lane, smooth_edge, "#2ca02c", "#d62728", lw=1.5)
        # Overlay
        draw_dividers(ax3, smooth_lane, smooth_edge, "#2ca02c", "#d62728", lw=0.6)

        plt.tight_layout()
        out2 = os.path.join(os.path.dirname(__file__), "spline_smoothing_loc0_zoom.png")
        fig2.savefig(out2, dpi=150)
        print(f"Saved zoom: {out2}")
        plt.close()


if __name__ == "__main__":
    main()
