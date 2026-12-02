from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
FIG_OUT = ROOT / "docs" / "thesis_presentation_assets" / "figures" / "real_curves"
HTML_FIG_OUT = ROOT / "outputs" / "tongji_stage_report_html" / "assets" / "figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)
HTML_FIG_OUT.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def split_runs(rows: list[dict], key: str = "global_step") -> list[list[dict]]:
    runs: list[list[dict]] = []
    cur: list[dict] = []
    prev = None
    for row in rows:
        step = row.get(key)
        if prev is not None and step <= prev:
            runs.append(cur)
            cur = []
        cur.append(row)
        prev = step
    if cur:
        runs.append(cur)
    return [r for r in runs if len(r) > 1]


def longest_run(path: Path) -> list[dict]:
    runs = split_runs(read_jsonl(path))
    return max(runs, key=len) if runs else []


def style_ax(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", color="#102a4c")
    ax.set_xlabel("Training step", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#475569", labelsize=9)


def savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()
    target = HTML_FIG_OUT / path.name
    target.write_bytes(path.read_bytes())


def plot_refined_ablation() -> None:
    base = longest_run(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_base_training_log.jsonl")
    vc = longest_run(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_vc_training_log.jsonl")
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.0))

    series = [(base, "Base", "#64748b"), (vc, "Traj+Veh+Curv", "#0f766e")]
    for rows, label, color in series:
        if not rows:
            continue
        x = [r["global_step"] for r in rows]
        axes[0].plot(x, [r.get("wm/loss_traj") for r in rows], label=label, color=color, linewidth=2.1)
        axes[1].plot(x, [r.get("wm/sigreg_deter+logits_loss") for r in rows], label=label, color=color, linewidth=2.1)
        axes[2].plot(x, [r.get("wm/loss_dyn") for r in rows], label=label, color=color, linewidth=2.1)

    style_ax(axes[0], "Trajectory consistency", "Aux. traj loss")
    style_ax(axes[1], "Continuous latent regularization", "SIGReg loss")
    style_ax(axes[2], "Latent dynamics fit", "Dynamics loss")
    for ax in axes:
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("World-model ablation without cross-run line artifacts", fontsize=17, fontweight="bold", x=0.02, ha="left", color="#0b1f3f")
    savefig(FIG_OUT / "df_traj_vc_ablation_clean.png")


def plot_refined_failures() -> None:
    kl = longest_run(ROOT / "meta_dreamer_pytorch" / "logs" / "kl_p2_training_log.jsonl")
    sig = longest_run(ROOT / "meta_dreamer_pytorch" / "logs" / "sigreg_p2_training_log.jsonl")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9))

    if kl:
        x = [r["global_step"] for r in kl]
        y = [r.get("wm/kl_loss", r.get("wm/loss_dyn")) for r in kl]
        axes[0].plot(x, y, color="#2563eb", linewidth=2.6)
        axes[0].fill_between(x, y, 0, color="#2563eb", alpha=0.08)
        axes[0].set_ylim(0, 1.25)
    style_ax(axes[0], "KL constraint saturates at free-bits floor", "KL loss")

    if sig:
        x = [r["global_step"] for r in sig]
        y = [r.get("wm/sigreg_loss", r.get("wm/loss_dyn")) for r in sig]
        axes[1].plot(x, y, color="#dc2626", linewidth=2.6)
        axes[1].fill_between(x, y, 0, color="#dc2626", alpha=0.08)
    style_ax(axes[1], "Discrete one-hot SIGReg diverges", "SIGReg loss")

    fig.suptitle("Failure cases motivating continuous latent regularization", fontsize=17, fontweight="bold", x=0.02, ha="left", color="#0b1f3f")
    savefig(FIG_OUT / "baseline_failures_clean.png")


def plot_closed_loop_metrics() -> None:
    methods = ["P3 imagination", "P4 closed-loop", "Online case"]
    merge = [0.0, 0.0, None]
    survival = [79.0, 79.5, None]
    collision = [21.0, 20.5, None]

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = range(len(methods))
    width = 0.24
    ax.bar([i - width for i in x[:2]], [v for v in merge[:2]], width, label="Merge success", color="#0f766e")
    ax.bar([i for i in x[:2]], [v for v in survival[:2]], width, label="Survival", color="#2563eb")
    ax.bar([i + width for i in x[:2]], [v for v in collision[:2]], width, label="Collision", color="#f97316")
    ax.text(2, 46, "single video\ncase study", ha="center", va="center", fontsize=12, color="#475569",
            bbox=dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#cbd5e1"))
    ax.set_xticks(list(x), methods)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Closed-loop evaluation separates survival from merge success", fontsize=14, fontweight="bold", loc="left", color="#102a4c")
    ax.grid(True, axis="y", color="#e5e7eb")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    savefig(FIG_OUT / "closed_loop_metrics_real_summary.png")


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size, index=0)
    return ImageFont.load_default()


def fit_image(path: Path, size: tuple[int, int]) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    x = (size[0] - img.width) // 2
    y = (size[1] - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas


def rounded(draw: ImageDraw.ImageDraw, xy, radius, outline, width=2, fill="white"):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def text(draw: ImageDraw.ImageDraw, xy, value: str, font, fill="#0b1f3f", anchor=None, align="left"):
    draw.multiline_text(xy, value, font=font, fill=fill, spacing=5, anchor=anchor, align=align)


def wrapped_text(draw: ImageDraw.ImageDraw, xy, value: str, font, width_chars: int, fill="#0b1f3f"):
    wrapped = "\n".join(textwrap.wrap(value, width=width_chars, break_long_words=False))
    draw.multiline_text(xy, wrapped, font=font, fill=fill, spacing=4)


def make_roadmap() -> None:
    W, H = 1920, 1080
    img = Image.new("RGB", (W, H), "#fbfdff")
    draw = ImageDraw.Draw(img)
    title_font = load_font(50, True)
    h_font = load_font(28, True)
    body_font = load_font(21)
    small_font = load_font(18)
    num_font = load_font(28, True)

    text(draw, (W // 2, 34), "Decoder-Free World Model for Highway Merge", title_font, anchor="ma")

    colors = ["#12386b", "#0f766e", "#ea580c", "#12386b"]
    heads = ["Data Construction", "Decoder-Free\nWorld Model", "Online Policy\nLearning", "Closed-Loop\nEvaluation"]
    xs = [30, 500, 1015, 1560]
    widths = [400, 430, 430, 330]
    y0, y1 = 120, 690
    thumbs = [
        [ROOT / "docs/thesis_figures/fig1_trajectories/loc6_merge_trajectories.png",
         ROOT / "docs/thesis_figures/fig1_scenes/loc6_merge_scene.png",
         ROOT / "docs/thesis_presentation_assets/figures/video_frames/gt_loc6_rec79_frame_08s.png"],
        [ROOT / "docs/thesis_presentation_assets/figures/real_curves/df_traj_p2_key.png",
         ROOT / "docs/thesis_presentation_assets/figures/real_curves/df_traj_vc_ablation_clean.png"],
        [ROOT / "docs/thesis_presentation_assets/figures/video_frames/gt_loc6_rec79_frame_08s.png",
         ROOT / "docs/thesis_presentation_assets/figures/video_frames/expH_ep460_frame_08s.png"],
        [ROOT / "docs/thesis_presentation_assets/figures/real_curves/closed_loop_metrics_real_summary.png",
         ROOT / "docs/thesis_presentation_assets/figures/video_frames/expH_ep460_frame_08s.png"],
    ]
    labels = [
        ["exiD merge tracks", "Lanelet / OpenDRIVE map", "MetaDrive BEV episodes"],
        ["CNN encoder + RSSM latent", "Barlow off-diag + SIGReg", "Phase / trajectory / reward heads"],
        ["GT-buffer initialization", "Trajectory manifold prior", "Phase-conditioned action reward"],
        ["Merge success / collision / survival", "GT vs policy BEV video", "Failure-triggered replay"],
    ]

    for i, (x, w, color, head) in enumerate(zip(xs, widths, colors, heads)):
        rounded(draw, (x, y0, x + w, y1), 18, color, width=4)
        draw.ellipse((x + 22, y0 + 24, x + 72, y0 + 74), fill=color)
        text(draw, (x + 47, y0 + 36), str(i + 1), num_font, fill="white", anchor="ma")
        text(draw, (x + 105, y0 + 28), head, h_font, fill=color)
        cy = y0 + 92
        for j in range(3):
            box = (x + 18, cy, x + w - 18, cy + 135)
            rounded(draw, box, 12, color, width=2, fill="#ffffff")
            if i < len(thumbs) and j < len(thumbs[i]) and thumbs[i][j].exists():
                thumb = fit_image(thumbs[i][j], (132, 88))
                img.paste(thumb, (x + 34, cy + 22))
            wrapped_text(draw, (x + 184, cy + 34), labels[i][j], body_font, width_chars=19 if w > 380 else 15)
            cy += 155
        if i < 3:
            ymid = (y0 + y1) // 2
            arrow = FancyArrowPatch((x + w + 15, ymid), (xs[i + 1] - 18, ymid),
                                    arrowstyle="simple", mutation_scale=38,
                                    fc="#102a4c", ec="#102a4c")
            fig_tmp, ax_tmp = plt.subplots()
            ax_tmp.add_patch(arrow)
            ax_tmp.set_xlim(0, W); ax_tmp.set_ylim(H, 0); ax_tmp.axis("off")
            fig_tmp.canvas.draw()
            plt.close(fig_tmp)
            draw.polygon([(x + w + 25, ymid - 16), (xs[i + 1] - 28, ymid - 16),
                          (xs[i + 1] - 28, ymid - 32), (xs[i + 1] - 2, ymid),
                          (xs[i + 1] - 28, ymid + 32), (xs[i + 1] - 28, ymid + 16),
                          (x + w + 25, ymid + 16)], fill="#102a4c")

    ev_y = 725
    rounded(draw, (30, ev_y, 1890, 1030), 18, "#12386b", width=3, fill="#ffffff")
    draw.rounded_rectangle((52, ev_y + 24, 172, ev_y + 62), radius=8, fill="#12386b")
    text(draw, (65, ev_y + 29), "Evidence", small_font, fill="white")
    # Evidence 1: real training curves.
    x0, yy0, x1, yy1 = 210, ev_y + 30, 735, ev_y + 260
    rounded(draw, (x0, yy0, x1, yy1), 8, "#d8e3ea", width=2, fill="#f8fafc")
    path = ROOT / "docs/thesis_presentation_assets/figures/real_curves/df_traj_vc_ablation_clean.png"
    if path.exists():
        thumb = fit_image(path, (x1 - x0 - 24, yy1 - yy0 - 54))
        img.paste(thumb, (x0 + 12, yy0 + 12))
    text(draw, ((x0 + x1) // 2, yy1 - 32), "Training curves", small_font, fill="#0b1f3f", anchor="ma")

    # Evidence 2: closed-loop metric table with documented historical values.
    x0, yy0, x1, yy1 = 780, ev_y + 30, 1230, ev_y + 260
    rounded(draw, (x0, yy0, x1, yy1), 8, "#d8e3ea", width=2, fill="#ffffff")
    text(draw, ((x0 + x1) // 2, yy0 + 18), "Closed-loop Metrics", h_font, fill="#0b1f3f", anchor="ma")
    cols = ["Setting", "Merge↑", "Collision↓", "Survival↑"]
    rows = [
        ("P3 imagination", "0.0", "21.0", "79.0"),
        ("P4 closed-loop", "0.0", "20.5", "79.5"),
        ("Online case", "video", "case", "study"),
    ]
    tx, ty = x0 + 24, yy0 + 58
    colw = [160, 82, 92, 86]
    draw.rectangle((tx, ty, x1 - 24, ty + 30), fill="#edf5f9", outline="#d8e3ea")
    cx = tx
    for c, wcol in zip(cols, colw):
        text(draw, (cx + 6, ty + 6), c, small_font, fill="#0b1f3f")
        cx += wcol
    for ridx, row in enumerate(rows):
        y = ty + 30 + ridx * 34
        draw.rectangle((tx, y, x1 - 24, y + 34), fill="#ffffff" if ridx % 2 == 0 else "#f8fafc", outline="#d8e3ea")
        cx = tx
        for c, wcol in zip(row, colw):
            fill = "#0f766e" if c == "0.0" and cx > tx else "#0b1f3f"
            text(draw, (cx + 6, y + 8), c, small_font, fill=fill)
            cx += wcol
    text(draw, ((x0 + x1) // 2, yy1 - 32), "Ablation table", small_font, fill="#0b1f3f", anchor="ma")

    # Evidence 3: GT vs policy video frames.
    x0, yy0, x1, yy1 = 1275, ev_y + 30, 1795, ev_y + 260
    rounded(draw, (x0, yy0, x1, yy1), 8, "#d8e3ea", width=2, fill="#f8fafc")
    text(draw, ((x0 + x1) // 2, yy0 + 18), "GT vs ExpH Video", h_font, fill="#0b1f3f", anchor="ma")
    gt = ROOT / "docs/thesis_presentation_assets/figures/video_frames/gt_loc6_rec79_frame_08s.png"
    ours = ROOT / "docs/thesis_presentation_assets/figures/video_frames/expH_ep460_frame_08s.png"
    frame_w, frame_h = 70, 70
    for row_idx, (label, pth) in enumerate([("GT", gt), ("ExpH", ours)]):
        y = yy0 + 58 + row_idx * 78
        text(draw, (x0 + 22, y + 20), label, small_font, fill="#0b1f3f")
        if pth.exists():
            thumb = fit_image(pth, (frame_w, frame_h))
            for k in range(5):
                px = x0 + 72 + k * 78
                img.paste(thumb, (px, y))
                draw.rectangle((px, y, px + frame_w, y + frame_h), outline="#d8e3ea", width=1)
        text(draw, (x0 + 72 + 5 * 78, y + 22), "...", body_font, fill="#0b1f3f")
    text(draw, ((x0 + x1) // 2, yy1 - 32), "Real BEV replay frames", small_font, fill="#0b1f3f", anchor="ma")

    out = FIG_OUT / "technical_roadmap_cvpr_style.png"
    img.save(out)
    (HTML_FIG_OUT / out.name).write_bytes(out.read_bytes())


def make_roadmap_from_reference() -> None:
    src = ROOT / "docs" / "thesis_presentation_assets" / "figures" / "technical_roadmap_image2_style.png"
    if not src.exists():
        return
    base_img = Image.open(src).convert("RGB")
    img = base_img.copy()
    W, H = img.size
    draw = ImageDraw.Draw(img)
    title_font = load_font(30, True)
    head_font = load_font(22, True)
    body_font = load_font(18)
    small_font = load_font(15)
    line = "#12386b"

    # Replace top-right metric cards with documented closed-loop summary.
    panel_x0, panel_y0, panel_x1, panel_y1 = int(W * 0.820), int(H * 0.170), int(W * 0.985), int(H * 0.655)
    draw.rounded_rectangle((panel_x0, panel_y0, panel_x1, panel_y1), radius=16, fill="white", outline=line, width=3)
    text(draw, ((panel_x0 + panel_x1) // 2, panel_y0 + 16), "Closed-Loop\nEvaluation", head_font, fill=line, anchor="ma", align="center")
    metrics = [
        ("Merge\nSuccess", [0, 0], "#0f766e", "%"),
        ("Collision", [21.0, 20.5], "#f97316", "%"),
        ("Survival", [79.0, 79.5], "#2563eb", "%"),
    ]
    card_h = 92
    for idx, (label, vals, color, unit) in enumerate(metrics):
        y = panel_y0 + 82 + idx * 104
        draw.rounded_rectangle((panel_x0 + 14, y, panel_x1 - 14, y + card_h), radius=10, fill="#fbfdff", outline=line, width=2)
        text(draw, (panel_x0 + 34, y + 24), label, body_font, fill="#0b1f3f")
        bx = panel_x0 + 150
        base = y + 68
        scale = 0.55
        for k, v in enumerate(vals):
            h = max(2, int(v * scale))
            x = bx + k * 38
            draw.rectangle((x, base - h, x + 22, base), fill=color, outline="#0b1f3f")
            text(draw, (x - 4, base + 8), f"{v:g}{unit}", small_font, fill="#0b1f3f")
        text(draw, (bx + 92, base - 34), "P3  P4", small_font, fill="#475569")
    y = panel_y0 + 82 + 3 * 104
    draw.rounded_rectangle((panel_x0 + 14, y, panel_x1 - 14, y + card_h), radius=10, fill="#fbfdff", outline=line, width=2)
    text(draw, (panel_x0 + 34, y + 18), "BEV\nVideo", body_font, fill="#0b1f3f")
    frame = ROOT / "docs/thesis_presentation_assets/figures/video_frames/expH_ep460_frame_08s.png"
    if frame.exists():
        thumb = fit_image(frame, (58, 58))
        for k in range(4):
            px = panel_x0 + 122 + k * 48
            img.paste(thumb, (px, y + 18))
            draw.rectangle((px, y + 18, px + 58, y + 76), outline="#d8e3ea")

    # Keep the original upper-right vector panel; only the evidence band is replaced.
    img.paste(base_img.crop((panel_x0 - 35, panel_y0 - 65, W, int(H * 0.690))),
              (panel_x0 - 35, panel_y0 - 65))

    # Replace lower evidence band with real curves, metric table, and video frames.
    ev_x0, ev_y0, ev_x1, ev_y1 = int(W * 0.012), int(H * 0.678), int(W * 0.988), int(H * 0.975)
    draw.rounded_rectangle((ev_x0, ev_y0, ev_x1, ev_y1), radius=14, fill="white", outline=line, width=2)
    draw.rounded_rectangle((ev_x0 + 12, ev_y0 + 18, ev_x0 + 116, ev_y0 + 52), radius=6, fill=line)
    text(draw, (ev_x0 + 24, ev_y0 + 24), "Evidence", body_font, fill="white")

    # Left: curves.
    x0, y0, x1, y1 = ev_x0 + 130, ev_y0 + 28, ev_x0 + 735, ev_y1 - 18
    draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill="#f8fafc", outline="#d8e3ea", width=2)
    text(draw, ((x0 + x1) // 2, y0 + 18), "Training Curves", head_font, fill=line, anchor="ma")
    p = ROOT / "docs/thesis_presentation_assets/figures/real_curves/df_traj_vc_ablation_clean.png"
    if p.exists():
        thumb = fit_image(p, (x1 - x0 - 36, y1 - y0 - 54))
        img.paste(thumb, (x0 + 18, y0 + 44))

    # Middle: table.
    x0, y0, x1, y1 = ev_x0 + 760, ev_y0 + 28, ev_x0 + 1160, ev_y1 - 18
    draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill="#ffffff", outline="#d8e3ea", width=2)
    text(draw, ((x0 + x1) // 2, y0 + 18), "Closed-Loop Metrics", head_font, fill=line, anchor="ma")
    cols = ["Setting", "Merge↑", "Coll.↓", "Surv.↑"]
    rows = [("P3 imag.", "0.0", "21.0", "79.0"), ("P4 eval.", "0.0", "20.5", "79.5"), ("Online", "case", "video", "case")]
    tx, ty = x0 + 20, y0 + 55
    colw = [128, 78, 78, 78]
    draw.rectangle((tx, ty, x1 - 20, ty + 28), fill="#edf5f9", outline="#cbd5e1")
    cx = tx
    for c, wcol in zip(cols, colw):
        text(draw, (cx + 5, ty + 6), c, small_font, fill="#0b1f3f")
        cx += wcol
    for ridx, row in enumerate(rows):
        yy = ty + 28 + ridx * 34
        draw.rectangle((tx, yy, x1 - 20, yy + 34), fill="#ffffff" if ridx % 2 == 0 else "#f8fafc", outline="#cbd5e1")
        cx = tx
        for c, wcol in zip(row, colw):
            text(draw, (cx + 5, yy + 8), c, small_font, fill="#0b1f3f")
            cx += wcol

    # Right: GT vs ExpH video strip.
    x0, y0, x1, y1 = ev_x0 + 1190, ev_y0 + 28, ev_x1 - 18, ev_y1 - 18
    draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill="#f8fafc", outline="#d8e3ea", width=2)
    text(draw, ((x0 + x1) // 2, y0 + 18), "GT vs ExpH Video", head_font, fill=line, anchor="ma")
    gt = ROOT / "docs/thesis_presentation_assets/figures/video_frames/gt_loc6_rec79_frame_08s.png"
    ours = ROOT / "docs/thesis_presentation_assets/figures/video_frames/expH_ep460_frame_08s.png"
    for row_idx, (label, path) in enumerate([("GT", gt), ("ExpH", ours)]):
        yy = y0 + 56 + row_idx * 75
        text(draw, (x0 + 24, yy + 22), label, body_font, fill="#0b1f3f")
        if path.exists():
            thumb = fit_image(path, (62, 62))
            for k in range(6):
                px = x0 + 78 + k * 72
                img.paste(thumb, (px, yy))
                draw.rectangle((px, yy, px + 62, yy + 62), outline="#d8e3ea")
        text(draw, (x1 - 42, yy + 22), "...", body_font, fill="#0b1f3f")

    out = FIG_OUT / "technical_roadmap_image2_realdata.png"
    img.save(out)
    (HTML_FIG_OUT / out.name).write_bytes(out.read_bytes())


def main() -> None:
    plot_refined_ablation()
    plot_refined_failures()
    plot_closed_loop_metrics()
    make_roadmap()
    make_roadmap_from_reference()
    print(f"Updated figures in {FIG_OUT}")


if __name__ == "__main__":
    main()
