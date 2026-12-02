"""
Visualize on-ramp geometric merge endpoints for all 7 exiD locations.

Reads merge_endpoints.json (extracted on HPC) + local SUMO net files.
Draws BEV-style map with:
  - Grey road network
  - Blue on-ramp edge highlight
  - Green main road edges at merge junction
  - Orange merge zone circles (25m radius)
  - Red triangles at merge endpoints

Usage:
    python scripts/figures/plot_merge_endpoints.py
    python scripts/figures/plot_merge_endpoints.py --loc 0
"""
import argparse, json, math, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "font.size": 10, "axes.titlesize": 12,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})

SUMO_HOME = os.environ.get("SUMO_HOME",
    "/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO/share/sumo")
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
import sumolib

PYTORCH_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO = os.path.join(PYTORCH_ROOT, "..")
MAP_DIR = os.path.join(REPO, "mirro_data_map")
OUT_DIR = os.path.join(REPO, "docs", "thesis_figures", "merge_endpoints")
os.makedirs(OUT_DIR, exist_ok=True)

with open(os.path.join(PYTORCH_ROOT, "merge_endpoints.json")) as f:
    MERGE_DATA = json.load(f)

LOC_NAMES = {
    0: "cologne_butzweiler", 1: "cologne_fortiib", 2: "aachen_brand",
    3: "bergheim_roemer", 4: "cologne_klettenberg", 5: "aachen_laurensberg",
    6: "merzenich_rather",
}

C_RAMP = "#4A7FD4";      C_RAMP_FILL = "#D6E4F7"
C_MERGE_ZONE = "#F5A623"; C_MERGE_POINT = "#D0021B"
C_MAIN = "#7ED321";      C_MAIN_FILL = "#E8F5E9"
C_OTHER = "#EDF3F4";     C_EDGE = "#CCCCCC"
C_BG = "#FFFFFF"


def _lane_polygon(shape, width):
    n = len(shape)
    if n < 2:
        return None, None
    hw = max(width, 1.5) / 2.0
    left, right = [], []
    for i in range(n):
        if i == 0:
            dx, dy = shape[1][0] - shape[0][0], shape[1][1] - shape[0][1]
        elif i == n - 1:
            dx, dy = shape[-1][0] - shape[-2][0], shape[-1][1] - shape[-2][1]
        else:
            dx, dy = shape[i + 1][0] - shape[i - 1][0], shape[i + 1][1] - shape[i - 1][1]
        length = math.hypot(dx, dy) or 1e-6
        nx, ny = -dy / length, dx / length
        left.append((shape[i][0] + nx * hw, shape[i][1] + ny * hw))
        right.append((shape[i][0] - nx * hw, shape[i][1] - ny * hw))
    px = [p[0] for p in left] + [p[0] for p in reversed(right)]
    py = [p[1] for p in left] + [p[1] for p in reversed(right)]
    return px, py


def plot_location(loc_id):
    data = MERGE_DATA[str(loc_id)]
    onramp_edges = set(data["onramp_edges"])

    net_xml = os.path.join(MAP_DIR, f"exid_loc{loc_id}_orig.net.xml")
    net = sumolib.net.readNet(net_xml, withInternal=True)

    # Compute crop bounds from all ramp edges
    all_pts = []
    for eid in onramp_edges:
        edge = net.getEdge(eid)
        if edge:
            for lane in edge.getLanes():
                for pt in lane.getShape():
                    all_pts.append((pt[0], pt[1]))

    if not all_pts:
        all_pts = [(0, 0)]
    all_pts = np.array(all_pts)
    pad = 120
    xmin, xmax = all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad
    ymin, ymax = all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_facecolor(C_BG)

    # Collect main road edges at merge
    main_edges = set()
    for rg in data["ramp_groups"]:
        main_edges.update(rg.get("main_roads", []))

    # Draw all roads
    for edge in net.getEdges():
        eid = edge.getID()
        if eid.startswith(":"):
            continue
        for lane in edge.getLanes():
            shape = lane.getShape()
            if len(shape) < 2:
                continue
            px, py = _lane_polygon(shape, lane.getWidth())
            if px is None:
                continue
            if eid in onramp_edges:
                continue  # draw later
            elif eid in main_edges:
                ax.fill(px, py, color=C_MAIN_FILL, alpha=0.35, linewidth=0)
                ax.plot(px + [px[0]], py + [py[0]], color=C_MAIN, linewidth=0.6, alpha=0.5)
            else:
                ax.fill(px, py, color=C_OTHER, alpha=0.5, linewidth=0)
                ax.plot(px + [px[0]], py + [py[0]], color=C_EDGE, linewidth=0.3, alpha=0.3)

    # Draw on-ramp edges (blue)
    for eid in onramp_edges:
        edge = net.getEdge(eid)
        if edge is None:
            continue
        for lane in edge.getLanes():
            shape = lane.getShape()
            if len(shape) < 2:
                continue
            px, py = _lane_polygon(shape, lane.getWidth())
            if px is None:
                continue
            ax.fill(px, py, color=C_RAMP_FILL, alpha=0.45, linewidth=0)
            ax.plot(px + [px[0]], py + [py[0]], color=C_RAMP, linewidth=1.2, alpha=0.8)

    # Draw merge endpoints and zones
    for rg in data["ramp_groups"]:
        for i, ep in enumerate(rg["merge_endpoints"]):
            mx, my = ep["x"], ep["y"]
            # Merge zone circle
            circle = plt.Circle((mx, my), 25, color=C_MERGE_ZONE, fill=True, alpha=0.12, zorder=3)
            ax.add_patch(circle)
            ax.plot(mx, my, marker="v", color=C_MERGE_ZONE, markersize=18,
                    markeredgecolor="#B87D00", markeredgewidth=1.5, zorder=5)
            ax.annotate(f"M", (mx + 12, my + 12), fontsize=9, fontweight="bold",
                       color="#B87D00", zorder=5)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=C_OTHER, edgecolor=C_EDGE, label="Road network"),
        mpatches.Patch(facecolor=C_RAMP_FILL, edgecolor=C_RAMP, label="On-ramp"),
        mpatches.Patch(facecolor=C_MAIN_FILL, edgecolor=C_MAIN, label="Main road (at merge)"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor=C_MERGE_ZONE,
                   markeredgecolor="#B87D00", markersize=10, label="Merge endpoint"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", framealpha=0.9, fontsize=9)

    split = "Train" if loc_id in [0, 2, 4, 5, 6] else "Test"
    ax.set_title(f"Location {loc_id}: {LOC_NAMES[loc_id]} [{split}] — On-Ramp Merge Endpoint",
                 fontsize=13, pad=10)
    ax.axis("off")

    out_path = os.path.join(OUT_DIR, f"loc{loc_id}_merge_endpoint.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def plot_summary():
    """2x4 summary figure."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 12))
    axes = axes.flatten()

    for loc_id in range(7):
        ax = axes[loc_id]
        data = MERGE_DATA[str(loc_id)]
        onramp_edges = set(data["onramp_edges"])

        net_xml = os.path.join(MAP_DIR, f"exid_loc{loc_id}_orig.net.xml")
        net = sumolib.net.readNet(net_xml, withInternal=True)

        # Crop bounds
        all_pts = []
        for eid in onramp_edges:
            edge = net.getEdge(eid)
            if edge:
                for lane in edge.getLanes():
                    for pt in lane.getShape():
                        all_pts.append((pt[0], pt[1]))
        if not all_pts:
            all_pts = [(0, 0)]
        all_pts = np.array(all_pts)
        pad = 80
        xmin, xmax = all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad
        ymin, ymax = all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")

        main_edges = set()
        for rg in data["ramp_groups"]:
            main_edges.update(rg.get("main_roads", []))

        # Roads
        for edge in net.getEdges():
            eid = edge.getID()
            if eid.startswith(":"):
                continue
            for lane in edge.getLanes():
                shape = lane.getShape()
                if len(shape) < 2:
                    continue
                px, py = _lane_polygon(shape, lane.getWidth())
                if px is None:
                    continue
                if eid in onramp_edges:
                    continue
                ax.fill(px, py, color=C_OTHER, alpha=0.5, linewidth=0)

        # Ramp edges
        for eid in onramp_edges:
            edge = net.getEdge(eid)
            if edge is None:
                continue
            for lane in edge.getLanes():
                shape = lane.getShape()
                if len(shape) < 2:
                    continue
                px, py = _lane_polygon(shape, lane.getWidth())
                if px is None:
                    continue
                ax.fill(px, py, color=C_RAMP, alpha=0.6, linewidth=0)

        # Endpoints
        for rg in data["ramp_groups"]:
            for ep in rg["merge_endpoints"]:
                ax.plot(ep["x"], ep["y"], marker="v", color=C_MERGE_POINT,
                       markersize=14, zorder=5)

        split = "Train" if loc_id in [0, 2, 4, 5, 6] else "Test"
        n_ramps = len(data["ramp_groups"])
        ax.set_title(f"Loc {loc_id}: {LOC_NAMES[loc_id]} [{split}]\n{n_ramps} ramp(s)",
                    fontsize=9)
        ax.axis("off")

    axes[7].set_visible(False)
    fig.suptitle("exiD Highway On-Ramp Merge Endpoints (Geometric, from SUMO Topology)",
                 fontsize=14, y=1.01)
    out_path = os.path.join(OUT_DIR, "all_locations_merge_endpoints.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loc", type=int, default=None)
    args = parser.parse_args()

    locs = [args.loc] if args.loc is not None else range(7)

    print(f"Drawing merge endpoints to: {OUT_DIR}/")
    for loc_id in locs:
        print(f"\nLocation {loc_id}: {LOC_NAMES[loc_id]}")
        data = MERGE_DATA[str(loc_id)]
        print(f"  On-ramp edges: {data['onramp_edges']}")
        for i, rg in enumerate(data["ramp_groups"]):
            eps = ", ".join(f"({ep['x']:.1f}, {ep['y']:.1f})" for ep in rg["merge_endpoints"])
            print(f"  Ramp {i+1}: edges={rg['edges']}, endpoint={eps}")
        plot_location(loc_id)

    if args.loc is None:
        plot_summary()

    print(f"\nAll outputs in: {OUT_DIR}/")


if __name__ == "__main__":
    main()
