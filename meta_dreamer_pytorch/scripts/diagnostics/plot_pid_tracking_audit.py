#!/usr/bin/env python3
"""Create paired bilingual audits for closed-loop reference PID rollouts.

The figure is a controller/map-contract diagnostic, not a learned-policy
result and not a true-merge-success plot.  It compares the centred exiD
reference coordinate system with the actual MetaDrive closed-loop path.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# macOS workstation font for the paired Chinese figure; DejaVu remains a
# portable fallback for server-side English rendering.
plt.rcParams["font.family"] = ["STHeiti", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


PALETTE = {
    "reference": "#6B7280",
    "actual": "#0072B2",
    "entry": "#009E73",
    "warning": "#D55E00",
    "grid": "#E5E7EB",
}


def load_item(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    summary_path = path.with_name(path.name.replace("_pid_rollout.npz", "_pid_summary.json"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as data:
        values = {key: np.asarray(data[key]) for key in data.files}
    required = {"position_m", "reference_position_m", "position_error_m", "step"}
    absent = required - set(values)
    if absent:
        raise ValueError(f"{path} does not contain {sorted(absent)}; rerun PID diagnostic with current script")
    return summary, values


def labels(language: str) -> dict[str, str]:
    if language == "zh":
        return {
            "title": "闭环参考轨迹 PID 审计（诊断，不作为 learned policy 或 true merge success）",
            "scope": "每个地点 1 条中密度、已确认完成的上匝道样本；真实 MetaDrive 物理闭环",
            "reference": "exiD 参考轨迹", "actual": "闭环实际轨迹", "start": "起点",
            "stable": "参考稳定入主路帧", "err": "位置误差", "warn": "2 m 参考线",
            "coord": "居中场景坐标 (m)", "step": "仿真步（25 Hz）", "error": "位置误差 (m)",
            "panel": "loc{loc} · {sample}\nP95={p95:.2f} m，末端={end}",
        }
    return {
        "title": "Closed-loop reference-trajectory PID audit (diagnostic; not learned-policy or true-merge success)",
        "scope": "One medium-density verified on-ramp sample per location; real MetaDrive physics in closed loop",
        "reference": "exiD reference trajectory", "actual": "actual closed-loop trajectory", "start": "start",
        "stable": "reference stable-mainline frame", "err": "position error", "warn": "2 m guide",
        "coord": "centred scenario coordinates (m)", "step": "simulation step (25 Hz)", "error": "position error (m)",
        "panel": "loc{loc} · {sample}\nP95={p95:.2f} m; end={end}",
    }


def plot(items: list[tuple[dict, dict[str, np.ndarray]]], out: Path, language: str) -> None:
    words = labels(language)
    fig, axes = plt.subplots(len(items), 2, figsize=(12.5, 3.35 * len(items)), constrained_layout=False)
    if len(items) == 1:
        axes = np.asarray([axes])
    fig.subplots_adjust(top=0.90, bottom=0.10, left=0.08, right=0.98, wspace=0.23, hspace=0.52)
    fig.suptitle(words["title"], fontsize=14, fontweight="bold", y=0.975)
    fig.text(0.5, 0.946, words["scope"], ha="center", va="center", fontsize=9, color="#4B5563")

    legend_handles = []
    for row, (summary, data) in enumerate(items):
        spatial, error = axes[row]
        sample = summary["sample"]
        reference = data["reference_position_m"]
        actual = data["position_m"]
        stable = int(summary["target_reference_stable_step"])
        p95 = float(summary["p95_position_error_m"])
        title = words["panel"].format(loc=sample["location_id"], sample=sample["sample_id"], p95=p95, end=summary["end_reason"])
        spatial.set_title(title, fontsize=10, pad=7)
        h_ref, = spatial.plot(reference[:, 0], reference[:, 1], color=PALETTE["reference"], lw=1.6, ls="--", label=words["reference"])
        h_actual, = spatial.plot(actual[:, 0], actual[:, 1], color=PALETTE["actual"], lw=1.9, label=words["actual"])
        h_start = spatial.scatter(reference[0, 0], reference[0, 1], s=33, marker="o", facecolor="white", edgecolor="#111827", linewidth=1.0, zorder=4, label=words["start"])
        stable_index = min(stable, len(reference) - 1)
        h_stable = spatial.scatter(reference[stable_index, 0], reference[stable_index, 1], s=46, marker="o", color=PALETTE["entry"], edgecolor="white", linewidth=0.7, zorder=5, label=words["stable"])
        spatial.set_aspect("equal", adjustable="box")
        spatial.set_xlabel(words["coord"])
        spatial.set_ylabel(words["coord"])
        spatial.grid(True, color=PALETTE["grid"], linewidth=0.6)

        steps = data["step"]
        h_err, = error.plot(steps, data["position_error_m"], color=PALETTE["actual"], lw=1.55, label=words["err"])
        h_warn = error.axhline(2.0, color=PALETTE["warning"], lw=1.1, ls=":", label=words["warn"])
        h_entry = error.axvline(stable, color=PALETTE["entry"], lw=1.1, ls="--", label=words["stable"])
        error.set_xlabel(words["step"])
        error.set_ylabel(words["error"])
        error.grid(True, color=PALETTE["grid"], linewidth=0.6)
        error.set_ylim(bottom=0)
        if row == 0:
            legend_handles = [h_ref, h_actual, h_start, h_stable, h_err, h_warn, h_entry]

    fig.legend(legend_handles, [item.get_label() for item in legend_handles], loc="lower center", ncol=4, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.006))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw bilingual closed-loop PID trajectory audits")
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="pid_reference_tracking_audit_v1")
    args = parser.parse_args()
    items = [load_item(path) for path in args.rollouts]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for language in ("zh", "en"):
        plot(items, args.output_dir / f"{args.name}_{language}.png", language)
    manifest = {
        "schema_version": 1,
        "kind": "closed_loop_reference_trajectory_pid_diagnostic",
        "not_a_policy_result": True,
        "source_rollouts": [str(path) for path in args.rollouts],
        "source_summaries": [str(path.with_name(path.name.replace("_pid_rollout.npz", "_pid_summary.json"))) for path in args.rollouts],
        "selection_scope": "one medium-density verified sample per selected exiD location",
        "labels": "final_onramp_experiment_manifest_v1 / final_density_balanced_online_selection_v1",
        "figures": [f"{args.name}_zh.png", f"{args.name}_en.png"],
    }
    (args.output_dir / f"{args.name}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
