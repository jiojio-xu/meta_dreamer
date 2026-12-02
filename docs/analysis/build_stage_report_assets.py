from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "thesis_presentation_assets" / "figures" / "real_curves"
OUT.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def style_ax(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=15, fontweight="bold", loc="left")
    ax.set_xlabel("Training step", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, color="#e5e7eb", linewidth=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#475569", labelsize=10)


def savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_kl_sigold() -> None:
    kl = read_jsonl(ROOT / "meta_dreamer_pytorch" / "logs" / "kl_p2_training_log.jsonl")
    sig = read_jsonl(ROOT / "meta_dreamer_pytorch" / "logs" / "sigreg_p2_training_log.jsonl")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2))

    if kl:
        x = [r["global_step"] for r in kl]
        y = [r.get("wm/kl_loss", r.get("wm/loss_dyn")) for r in kl]
        axes[0].plot(x, y, color="#2563eb", linewidth=2.8)
        axes[0].scatter(x[-1], y[-1], color="#1d4ed8", s=38, zorder=3)
        axes[0].annotate(f"{y[-1]:.1f}", (x[-1], y[-1]), xytext=(8, 8),
                         textcoords="offset points", fontsize=10, color="#1d4ed8")
    style_ax(axes[0], "KL baseline: posterior collapse", "KL loss")
    axes[0].set_ylim(0.0, 1.25)

    if sig:
        x = [r["global_step"] for r in sig]
        y = [r.get("wm/sigreg_loss", r.get("wm/loss_dyn")) for r in sig]
        axes[1].plot(x, y, color="#dc2626", linewidth=2.8)
        axes[1].scatter(x[-1], y[-1], color="#b91c1c", s=38, zorder=3)
        axes[1].annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(-42, 8),
                         textcoords="offset points", fontsize=10, color="#b91c1c")
    style_ax(axes[1], "SIGReg on one-hot: distribution mismatch", "SIGReg loss")

    fig.suptitle("Baseline failures from real training logs", fontsize=18, fontweight="bold", x=0.02, ha="left")
    savefig(OUT / "baseline_failures_real_logs.png")


def plot_barlow_sigreg_from_vc() -> None:
    vc = read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_vc_training_log.jsonl")
    base = read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_base_training_log.jsonl")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2))

    for rows, label, color in [(base, "Traj only", "#64748b"), (vc, "Veh+Curv", "#0f766e")]:
        if not rows:
            continue
        x = [r["global_step"] for r in rows]
        y = [r.get("wm/loss_traj") for r in rows]
        axes[0].plot(x, y, label=label, color=color, linewidth=2.2)
    style_ax(axes[0], "Auxiliary trajectory loss", "Traj loss")
    axes[0].legend(frameon=False, fontsize=10)

    for rows, label, color in [(base, "Traj only", "#64748b"), (vc, "Veh+Curv", "#0f766e")]:
        if not rows:
            continue
        x = [r["global_step"] for r in rows]
        y = [r.get("wm/sigreg_deter+logits_loss") for r in rows]
        axes[1].plot(x, y, label=label, color=color, linewidth=2.2)
    style_ax(axes[1], "Continuous-state SIGReg remains stable", "SIGReg loss")
    axes[1].legend(frameon=False, fontsize=10)

    fig.suptitle("World-model auxiliary-head ablation from real logs", fontsize=18, fontweight="bold", x=0.02, ha="left")
    savefig(OUT / "df_traj_vc_ablation_real_logs.png")


def plot_bc_history() -> None:
    base = read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "bc_traj_base_training_log.jsonl")
    vc = read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "bc_traj_vc_training_log.jsonl")
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for rows, label, color in [(base, "BC traj base", "#64748b"), (vc, "BC traj VC", "#7c3aed")]:
        if not rows:
            continue
        x = [r["global_step"] for r in rows]
        y = [r.get("bc_loss") for r in rows]
        ax.plot(x, y, label=label, color=color, linewidth=2.2)
    style_ax(ax, "Historical offline BC fits actions but fails closed loop", "BC loss")
    ax.legend(frameon=False, fontsize=10)
    savefig(OUT / "historical_bc_loss_real_logs.png")


def copy_existing_real_figures() -> None:
    for src in [
        ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_vc_vs_base_key.png",
        ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_p2_key.png",
        ROOT / "meta_dreamer_pytorch" / "plots" / "bc_p3_traj_vc_vs_base.png",
        ROOT / "docs" / "thesis_figures" / "fig2_merge_statistics.png",
        ROOT / "docs" / "thesis_figures" / "fig3_trajectory_distributions.png",
        ROOT / "docs" / "thesis_figures" / "fig5_trajectory_detail.png",
        ROOT / "docs" / "thesis_presentation_assets" / "figures" / "technical_roadmap_image2_style.png",
    ]:
        if src.exists():
            shutil.copy2(src, OUT / src.name)


def main() -> None:
    plot_kl_sigold()
    plot_barlow_sigreg_from_vc()
    plot_bc_history()
    copy_existing_real_figures()
    print(f"Wrote assets to {OUT}")


if __name__ == "__main__":
    main()
