"""
Plot comprehensive trajectory statistics from cached stats JSON.

Usage:
    python scripts/figures/plot_trajectory_stats.py \
        --stats logs/online_traj_stats.json \
        --selection mirro_data_map/exid_online_selection.json \
        --plot-dir logs/plots_online_selection
"""

import argparse
import json
import os
import numpy as np
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THESIS_COLORS = {
    "blue":   "#2166AC", "red": "#B2182B", "green": "#4DAF4A",
    "orange": "#FF7F00", "purple": "#984EA3", "grey": "#999999",
}
THESIS_PALETTE = [THESIS_COLORS[c] for c in ["blue", "red", "green", "orange", "purple"]]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 12,
    "axes.titlesize": 14, "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "figure.dpi": 150, "savefig.dpi": 200,
    "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
})


def load_data(args):
    with open(args.stats) as f:
        all_stats = json.load(f)
    with open(args.selection) as f:
        sel_data = json.load(f)

    sel_rids_tids = set()
    for loc, items in sel_data.items():
        for it in items:
            sel_rids_tids.add((it["rid"], it["tid"]))

    sel_stats = [s for s in all_stats if (s["rid"], s["tid"]) in sel_rids_tids]

    # Assign density bins to selected
    for s in sel_stats:
        loc_items = [it for l, items in sel_data.items() for it in items
                     if it["rid"] == s["rid"] and it["tid"] == s["tid"]]
        if loc_items:
            s["density_bin"] = loc_items[0].get("density_bin", "?")

    return all_stats, sel_stats


def plot_merge_duration_vs_density(all_stats, sel_stats, save_dir):
    """Scatter: merge duration vs traffic density."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter([s["density"] for s in all_stats],
               [s["pre_frames"] / 25 for s in all_stats],
               c=THESIS_COLORS["grey"], alpha=0.15, s=10, label="All")
    ax.scatter([s["density"] for s in sel_stats],
               [s["pre_frames"] / 25 for s in sel_stats],
               c=THESIS_COLORS["red"], alpha=0.8, s=40, edgecolors="white",
               linewidth=0.5, label="Selected", zorder=5)

    ax.set_xlabel("Traffic Density (vehicles)")
    ax.set_ylabel("Pre-merge Duration (s)")
    ax.set_title(f"Merge Duration vs Traffic Density\n(All: {len(all_stats)}, Selected: {len(sel_stats)})")
    ax.legend(frameon=False)
    plt.tight_layout()
    path = os.path.join(save_dir, "duration_vs_density.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_speed_vs_density(all_stats, sel_stats, save_dir):
    """Pre and post-merge speed vs density."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, key, title in [
        (axes[0], "pre_speed_ms", "Pre-Merge Speed vs Density"),
        (axes[1], "post_speed_ms", "Post-Merge Speed vs Density"),
    ]:
        ax.scatter([s["density"] for s in all_stats], [s[key] for s in all_stats],
                   c=THESIS_COLORS["grey"], alpha=0.15, s=10)
        ax.scatter([s["density"] for s in sel_stats], [s[key] for s in sel_stats],
                   c=THESIS_COLORS["red"], alpha=0.8, s=30, edgecolors="white",
                   linewidth=0.5, zorder=5)
        ax.set_xlabel("Traffic Density (vehicles)")
        ax.set_ylabel("Speed (m/s)")
        ax.set_title(title)

    plt.tight_layout()
    path = os.path.join(save_dir, "speed_vs_density.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_per_location_bar(all_stats, sel_stats, train_locs, save_dir):
    """Per-location: trajectory count and mean density bar charts."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    loc_labels = [str(l) for l in train_locs]

    # Count
    ax = axes[0]
    all_counts = [len([s for s in all_stats if s["loc_id"] == l]) for l in train_locs]
    sel_counts = [len([s for s in sel_stats if s["loc_id"] == l]) for l in train_locs]
    x = np.arange(len(train_locs))
    w = 0.35
    ax.bar(x - w/2, all_counts, w, color=THESIS_COLORS["blue"], alpha=0.7, label="All")
    ax.bar(x + w/2, sel_counts, w, color=THESIS_COLORS["red"], alpha=0.8, label="Selected")
    ax.set_xticks(x)
    ax.set_xticklabels(loc_labels)
    ax.set_ylabel("Num Trajectories")
    ax.set_title("Trajectory Count per Location")
    ax.legend(frameon=False)
    # Log scale to see small bars
    ax.set_yscale("log")

    # Mean density
    ax = axes[1]
    all_dens = [np.mean([s["density"] for s in all_stats if s["loc_id"] == l]) for l in train_locs]
    sel_dens = [np.mean([s["density"] for s in sel_stats if s["loc_id"] == l]) for l in train_locs]
    ax.bar(x - w/2, all_dens, w, color=THESIS_COLORS["blue"], alpha=0.7, label="All")
    ax.bar(x + w/2, sel_dens, w, color=THESIS_COLORS["red"], alpha=0.8, label="Selected")
    ax.set_xticks(x)
    ax.set_xticklabels(loc_labels)
    ax.set_ylabel("Mean Density (vehicles)")
    ax.set_title("Mean Traffic Density per Location")
    ax.legend(frameon=False)

    plt.tight_layout()
    path = os.path.join(save_dir, "per_location_bar.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_correlation_matrix(all_stats, sel_stats, save_dir):
    """Correlation heatmap of key features."""
    features = ["density", "pre_frames", "post_frames", "pre_speed_ms",
                "post_speed_ms", "same_dir_vehicles_near_merge", "total_frames"]
    labels = ["Density", "Pre-frames", "Post-frames", "Pre-speed",
              "Post-speed", "Same-dir veh", "Total frames"]

    data = np.array([[s[f] for f in features] for s in all_stats])
    corr = np.corrcoef(data.T)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                    fontsize=9, color="white" if abs(corr[i,j]) > 0.6 else "black")
    ax.set_title(f"Feature Correlation Matrix (N={len(all_stats)})")
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    path = os.path.join(save_dir, "correlation_matrix.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_lead_dhw_distribution(all_stats, sel_stats, save_dir):
    """Lead vehicle DHW at merge point."""
    dhw_all = [s["lead_dhw_at_merge"] for s in all_stats if s["lead_dhw_at_merge"] > 0]
    dhw_sel = [s["lead_dhw_at_merge"] for s in sel_stats if s["lead_dhw_at_merge"] > 0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.hist(dhw_all, bins=50, color=THESIS_COLORS["blue"], alpha=0.7,
            edgecolor="white", linewidth=0.3)
    ax.axvline(np.median(dhw_all), color=THESIS_COLORS["red"], linestyle="--",
               label=f"Median={np.median(dhw_all):.1f}m")
    ax.set_xlabel("Lead DHW at Merge (m)")
    ax.set_ylabel("Count")
    ax.set_title(f"All Trajectories (N={len(dhw_all)})")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.hist(dhw_sel, bins=15, color=THESIS_COLORS["green"], alpha=0.7,
            edgecolor="white", linewidth=0.3)
    ax.axvline(np.median(dhw_sel), color=THESIS_COLORS["red"], linestyle="--",
               label=f"Median={np.median(dhw_sel):.1f}m")
    ax.set_xlabel("Lead DHW at Merge (m)")
    ax.set_ylabel("Count")
    ax.set_title(f"Selected (N={len(dhw_sel)})")
    ax.legend(frameon=False)

    fig.suptitle("Lead Vehicle Distance Headway at Merge Point", y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "lead_dhw.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_density_bin_stats(sel_stats, save_dir):
    """Radar/spider chart for each density bin showing multi-dimensional comparison."""
    bin_colors = {"Low": THESIS_COLORS["green"], "Mid": THESIS_COLORS["orange"],
                  "High": THESIS_COLORS["red"]}

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    metrics = [
        ("pre_frames", "Pre-merge dur (s)", lambda x: x / 25),
        ("post_frames", "Post-merge dur (s)", lambda x: x / 25),
        ("pre_speed_ms", "Pre-merge speed (m/s)", lambda x: x),
        ("post_speed_ms", "Post-merge speed (m/s)", lambda x: x),
        ("same_dir_vehicles_near_merge", "Same-dir vehicles", lambda x: x),
        ("lead_dhw_at_merge", "Lead DHW (m)", lambda x: max(0, x)),
    ]

    for (key, title, fn), ax in zip(metrics, axes.flat):
        for bin_name in ["Low", "Mid", "High"]:
            vals = [fn(s[key]) for s in sel_stats
                    if s.get("density_bin", "") == bin_name and s[key] > -10]
            if vals:
                ax.hist(vals, bins=10, alpha=0.4, color=bin_colors[bin_name],
                        label=bin_name, edgecolor="white", linewidth=0.3)
        ax.set_xlabel(title)
        ax.set_ylabel("Count")
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Feature Distributions by Traffic Density Bin", y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "density_bin_stats.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--plot-dir", default="./logs/plots_online_selection")
    parser.add_argument("--train-locs", type=int, nargs="+", default=[0, 2, 4, 5, 6])
    args = parser.parse_args()

    os.makedirs(args.plot_dir, exist_ok=True)
    all_stats, sel_stats = load_data(args)

    print(f"All: {len(all_stats)}, Selected: {len(sel_stats)}")
    print("\nGenerating additional plots...")

    plot_merge_duration_vs_density(all_stats, sel_stats, args.plot_dir)
    plot_speed_vs_density(all_stats, sel_stats, args.plot_dir)
    plot_per_location_bar(all_stats, sel_stats, args.train_locs, args.plot_dir)
    plot_correlation_matrix(all_stats, sel_stats, args.plot_dir)
    plot_lead_dhw_distribution(all_stats, sel_stats, args.plot_dir)
    plot_density_bin_stats(sel_stats, args.plot_dir)

    print(f"\nAll plots saved to: {args.plot_dir}")


if __name__ == "__main__":
    main()
