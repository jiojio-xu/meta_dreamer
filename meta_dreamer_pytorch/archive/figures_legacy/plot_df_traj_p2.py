#!/usr/bin/env python3
"""Plot Phase 2 WM training: df_traj_vc (1480109) vs df_traj_base (1478738) from HPC JSONL."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUT_DIR, exist_ok=True)

DATA = {
    "df_traj_base": os.path.join(OUT_DIR, "df_traj_base_training_log.jsonl"),
    "df_traj_vc":   os.path.join(OUT_DIR, "df_traj_vc_training_log.jsonl"),
}

COLORS = {"df_traj_base": "#d62728", "df_traj_vc": "#1f77b4"}


def split_segments(items):
    """Deduplicate by step (keep last), then split at step drops > 100."""
    if not items:
        return [items]
    # Deduplicate: keep last entry for each step
    dedup = {}
    for l in items:
        dedup[l["global_step"]] = l
    items = sorted(dedup.values(), key=lambda x: x["global_step"])
    # Split at step drops
    segments = []
    cur = [items[0]]
    for i in range(1, len(items)):
        diff = items[i]["global_step"] - items[i-1]["global_step"]
        if diff < -10:  # big drop → new run
            segments.append(cur)
            cur = []
        elif diff == 0:  # duplicate (shouldn't happen after dedup)
            continue
        cur.append(items[i])
    if cur:
        segments.append(cur)
    return segments


# Load
all_data = {}
all_keys = set()
for name, path in DATA.items():
    with open(path) as f:
        lines = [json.loads(l) for l in f]
    # Phase2 only
    lines = [l for l in lines if l.get("phase") == "phase2"]
    all_data[name] = lines
    for l in lines:
        all_keys.update(l.keys())

# Filter to wm/ metrics, sort
metric_keys = sorted([k for k in all_keys if k.startswith("wm/")])
print(f"Metrics: {metric_keys}")

# Split into segments + print summary
segments = {}
for name in all_data:
    segs = split_segments(all_data[name])
    segments[name] = segs
    starts = [f"{s[0]['global_step']}→{s[-1]['global_step']}({len(s)})" for s in segs]
    print(f"{name}: {len(segs)} segments: {', '.join(starts)}")


def plot_data_for_name(ax, name, key, base_alpha=0.85, linewidth=1.3):
    """Plot all segments for a given (name, key), each as a separate line."""
    segs = segments[name]
    for si, seg in enumerate(segs):
        items = [l for l in seg if key in l]
        if not items:
            continue
        steps = [l["global_step"] for l in items]
        vals = [l[key] for l in items]
        # Fade older segments
        alpha = base_alpha if si == len(segs) - 1 else 0.3
        label = name if si == len(segs) - 1 else None
        ax.plot(steps, vals, color=COLORS[name], alpha=alpha, linewidth=linewidth, label=label)
        # Annotate final of last segment only
        if si == len(segs) - 1 and vals:
            ax.annotate(f"{vals[-1]:.4f}", (steps[-1], vals[-1]),
                        textcoords="offset points", xytext=(6, -2), fontsize=6, color=COLORS[name])
        # Mark restart points with a dot
        if si < len(segs) - 1 and vals:
            ax.plot(steps[0], vals[0], 'x', color=COLORS[name], markersize=5, alpha=0.5)


# ── Grid plot ──
n = len(metric_keys)
n_cols = 3
n_rows = (n + n_cols - 1) // n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
fig.suptitle("Phase 2 WM — df_traj_vc vs df_traj_base", fontsize=13, fontweight="bold")
axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

for i, key in enumerate(metric_keys):
    ax = axes[i]
    for name in DATA:
        plot_data_for_name(ax, name, key)
    ax.set_title(key.replace("wm/", ""), fontsize=8)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.3)
    if i == 0:
        ax.legend(fontsize=7)

for j in range(n, len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
out = os.path.join(OUT_DIR, "df_traj_p2_vc_vs_base.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")

# ── Summary: total loss + traj loss ──
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle("Phase 2 Key Losses — df_traj_vc vs df_traj_base", fontsize=13, fontweight="bold")

for ax, key, ylabel in [
    (ax1, "wm/loss_total", "Total Loss"),
    (ax2, "wm/loss_traj", "Trajectory Loss (MSE)"),
]:
    for name in DATA:
        plot_data_for_name(ax, name, key, linewidth=1.8)
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
out2 = os.path.join(OUT_DIR, "df_traj_p2_key.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
print(f"Saved: {out2}")
print("Done!")
