#!/usr/bin/env python3
"""Plot training curves for df_traj_vc (1480109) vs df_traj_base (1478738)."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUT_DIR, exist_ok=True)

# ── WandB ────────────────────────────────────────────────────────────
import wandb
api = wandb.Api()

ENTITY = "jiojioxu-tongji-university"
PROJECT = "sigreg-dreamer"

RUN_IDS = {
    "df_traj_vc":   "au9bh30s",
    "df_traj_base": "jb2c196b",
}

# Fetch runs
runs = {}
for name, rid in RUN_IDS.items():
    print(f"Fetching {name} ({rid})...")
    try:
        run = api.run(f"{ENTITY}/{PROJECT}/{rid}")
        runs[name] = run
        print(f"  OK: {run.name}, state={run.state}")
    except Exception as e:
        print(f"  FAILED: {e}")

if len(runs) < 2:
    print("ERROR: Could not fetch both runs. Check WandB connectivity.")
    sys.exit(1)

# ── Fetch history ────────────────────────────────────────────────────
def get_metrics(run, max_points=50000):
    """Pull scalar history and downsample if needed."""
    history = list(run.scan_history())
    if not history:
        return {}
    # Downsample
    if len(history) > max_points:
        step = len(history) // max_points
        history = history[::step]
    # Aggregate by key: list of (step, value)
    metrics = {}
    for row in history:
        s = row.get("global_step") or row.get("_step") or row.get("train/step", 0)
        for k, v in row.items():
            if not k.startswith("_") and isinstance(v, (int, float)):
                metrics.setdefault(k, []).append((s, v))
    # Sort by step
    for k in metrics:
        metrics[k].sort(key=lambda x: x[0])
    return metrics

data = {}
for name, run in runs.items():
    print(f"Loading history for {name}...")
    data[name] = get_metrics(run)

# ── Plot ─────────────────────────────────────────────────────────────
# Figure out what metrics to plot
# Collect all keys that both runs share (or at least one has)
shared_keys = set()
for name in data:
    shared_keys.update(data[name].keys())
# Filter to likely training metrics
train_keys = sorted([k for k in shared_keys
                     if "/" in k and not k.startswith("_")
                     and "grad" not in k.lower()
                     and "param" not in k.lower()])

print(f"\nFound {len(train_keys)} training metrics: {train_keys[:20]}...")

# Plot in a grid
n_cols = 4
n_rows = (len(train_keys) + n_cols - 1) // n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
fig.suptitle("df_traj_vc (1480109) vs df_traj_base (1478738)", fontsize=14, fontweight="bold")
axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

for i, key in enumerate(train_keys):
    ax = axes[i]
    for name, color in [("df_traj_vc", "#1f77b4"), ("df_traj_base", "#d62728")]:
        if key in data[name]:
            steps, vals = zip(*data[name][key])
            ax.plot(steps, vals, color=color, alpha=0.8, linewidth=1.2, label=name)
    ax.set_title(key, fontsize=8)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.25)
    if i == 0:
        ax.legend(fontsize=7)

# Hide unused axes
for j in range(len(train_keys), len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "df_traj_vc_vs_base.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")

# ── Key metrics summary plot ─────────────────────────────────────────
# Find key metrics
key_patterns = [
    "wm/loss_total", "wm/loss_rec", "wm/loss_dyn", "wm/sigreg_loss",
    "wm/traj_loss", "wm/speed_loss", "wm/loss_rew", "wm/loss_con",
    "wm/jepa_loss", "wm/phase_loss",
    "train/lr",
]

fig2, axes2 = plt.subplots(3, 4, figsize=(16, 10))
fig2.suptitle("df_traj_vc vs df_traj_base — Key Metrics", fontsize=14, fontweight="bold")
axes2 = axes2.flatten()

plotted = 0
for key in key_patterns:
    found = False
    for dkey in train_keys:
        if key in dkey.lower():
            ax = axes2[plotted]
            for name, color in [("df_traj_vc", "#1f77b4"), ("df_traj_base", "#d62728")]:
                if dkey in data[name]:
                    steps, vals = zip(*data[name][dkey])
                    ax.plot(steps, vals, color=color, alpha=0.8, linewidth=1.5, label=name)
            ax.set_title(dkey.split("/")[-1] if "/" in dkey else dkey, fontsize=9)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)
            if plotted == 0:
                ax.legend(fontsize=8)
            plotted += 1
            found = True
            break
    if found and plotted >= len(axes2):
        break

# Hide unused
for j in range(plotted, len(axes2)):
    axes2[j].set_visible(False)

plt.tight_layout()
out_path2 = os.path.join(OUT_DIR, "df_traj_vc_vs_base_key.png")
plt.savefig(out_path2, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path2}")
print("Done!")
