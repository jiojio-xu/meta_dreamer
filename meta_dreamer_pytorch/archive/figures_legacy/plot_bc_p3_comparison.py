#!/usr/bin/env python3
"""Plot Phase 3 BC training curves: bc_traj_vc vs bc_traj_base."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUT_DIR, exist_ok=True)

DATA = {
    "bc_traj_base": os.path.join(OUT_DIR, "bc_traj_base_training_log.jsonl"),
    "bc_traj_vc":   os.path.join(OUT_DIR, "bc_traj_vc_training_log.jsonl"),
}

COLORS = {"bc_traj_base": "#d62728", "bc_traj_vc": "#1f77b4"}

fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle("Phase 3 BC Pretraining — bc_traj_vc vs bc_traj_base", fontsize=13, fontweight="bold")

for name, path in DATA.items():
    with open(path) as f:
        lines = [json.loads(l) for l in f]
    steps = [l["global_step"] for l in lines]
    loss = [l["bc_loss"] for l in lines]
    ax.plot(steps, loss, color=COLORS[name], alpha=0.85, linewidth=1.8, label=name)
    # Annotate final
    ax.annotate(f"{loss[-1]:.4f}", (steps[-1], loss[-1]),
                textcoords="offset points", xytext=(8, 0), fontsize=8, color=COLORS[name])

ax.set_xlabel("Step")
ax.set_ylabel("BC Loss (MSE)")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_title("Behavior Cloning Loss")
plt.tight_layout()

out_path = os.path.join(OUT_DIR, "bc_p3_traj_vc_vs_base.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")
