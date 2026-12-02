from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "tongji_stage_report_html" / "assets" / "figures"
DOC_OUT = ROOT / "docs" / "thesis_presentation_assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DOC_OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0b1f45"
TEAL = "#0f766e"
BLUE = "#2563eb"
ORANGE = "#f97316"
GRAY = "#64748b"
RED = "#dc2626"
GRID = "#e7edf4"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def split_longest(rows: list[dict], key: str = "global_step") -> list[dict]:
    runs, cur, prev = [], [], None
    for row in rows:
        step = row.get(key)
        if step is None:
            continue
        if prev is not None and step <= prev and cur:
            runs.append(cur)
            cur = []
        cur.append(row)
        prev = step
    if cur:
        runs.append(cur)
    return max(runs, key=len) if runs else []


def smooth(vals: list[tuple[float, float]], window: int = 9) -> list[tuple[float, float]]:
    if len(vals) < 3:
        return vals
    window = max(3, min(window, len(vals)))
    half = window // 2
    out = []
    for i, (x, _) in enumerate(vals):
        lo, hi = max(0, i - half), min(len(vals), i + half + 1)
        out.append((x, sum(y for _, y in vals[lo:hi]) / (hi - lo)))
    return out


def esc(s: object) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=16, color=NAVY, weight=500, anchor="start", extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}" {extra}>{esc(s)}</text>'


def line(x1, y1, x2, y2, color=GRID, sw=1):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>'


def rect(x, y, w, h, stroke="#dbe4ee", fill="#fff", r=8, sw=1):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def points(vals: list[tuple[float, float]], box, xspan, yspan, log=False, do_smooth: bool = True) -> str:
    if not vals:
        return ""
    if do_smooth:
        vals = smooth(vals, max(5, len(vals) // 28))
    x0, y0, w, h = box
    xmin, xmax = xspan
    ymin, ymax = yspan
    if log:
        ymin = max(ymin, 1e-6)
        lymin, lymax = math.log10(ymin), math.log10(max(ymax, ymin * 10))
    keep = max(1, len(vals) // 220)
    pts = []
    for x, y in vals[::keep]:
        px = x0 + (x - xmin) / max(1e-9, xmax - xmin) * w
        if log:
            py = y0 + h - (math.log10(max(y, ymin)) - lymin) / max(1e-9, lymax - lymin) * h
        else:
            py = y0 + h - (y - ymin) / max(1e-9, ymax - ymin) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def chart(x, y, w, h, title, series, ylabel="Loss", log=False) -> str:
    all_vals = [p for _, vals, _ in series for p in vals if math.isfinite(p[1]) and (not log or p[1] > 0)]
    if not all_vals:
        return ""
    xs = [p[0] for p in all_vals]
    ys = [p[1] for p in all_vals]
    ymin, ymax = (max(min(ys), 1e-6), max(ys)) if log else (min(ys), max(ys))
    if ymax <= ymin:
        ymax = ymin + 1
    box = (x + 44, y + 44, w - 64, h - 78)
    out = [rect(x, y, w, h), text(x + 14, y + 26, title, 15, NAVY, 800)]
    bx, by, bw, bh = box
    for i in range(4):
        out.append(line(bx, by + bh * i / 3, bx + bw, by + bh * i / 3))
        out.append(line(bx + bw * i / 3, by, bx + bw * i / 3, by + bh))
    out.append(line(bx, by + bh, bx + bw, by + bh, "#cbd5e1", 1.2))
    out.append(line(bx, by, bx, by + bh, "#cbd5e1", 1.2))
    for label, vals, color in series:
        raw_pts = points(vals, box, (min(xs), max(xs)), (ymin, ymax), log, do_smooth=False)
        if raw_pts:
            out.append(f'<polyline points="{raw_pts}" fill="none" stroke="{color}" stroke-width="0.9" opacity="0.28" stroke-linecap="round" stroke-linejoin="round"/>')
    for label, vals, color in series:
        smooth_pts = points(vals, box, (min(xs), max(xs)), (ymin, ymax), log, do_smooth=True)
        if smooth_pts:
            out.append(f'<polyline points="{smooth_pts}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>')
    out.append(text(bx + bw / 2, y + h - 14, "Training step", 11, "#475569", 500, "middle"))
    out.append(text(x + 16, by + bh / 2, ylabel, 11, "#475569", 500, "middle", f'transform="rotate(-90 {x + 16} {by + bh / 2})"'))
    return "\n".join(out)


def series(rows: list[dict], key: str, xkey: str = "global_step") -> list[tuple[float, float]]:
    out = []
    for r in rows:
        v = r.get(key)
        if v is not None:
            out.append((float(r[xkey]), float(v)))
    return out


def wrap(width, height, title, body):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:"Times New Roman","Microsoft YaHei",serif}</style>',
        '<rect width="100%" height="100%" fill="#fff"/>',
        text(24, 38, title, 26, NAVY, 800),
        body,
        '</svg>',
    ])


def save(name: str, svg: str):
    for folder in [OUT, DOC_OUT]:
        (folder / name).write_text(svg)
    print(OUT / name)


def build_world_model():
    base = split_longest(read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_base_training_log.jsonl"))
    vc = split_longest(read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_vc_training_log.jsonl"))
    body = []
    charts = [
        ("Trajectory consistency", "wm/loss_traj"),
        ("Continuous latent regularization", "wm/sigreg_deter+logits_loss"),
        ("Latent dynamics fit", "wm/loss_dyn"),
    ]
    for i, (title, key) in enumerate(charts):
        body.append(chart(28 + i * 370, 64, 340, 230, title, [("Base", series(base, key), GRAY), ("Traj+Veh+Curv", series(vc, key), TEAL)], log=True))
    body.append(line(885, 35, 925, 35, GRAY, 3))
    body.append(text(934, 40, "Base", 14, GRAY, 700))
    body.append(line(885, 58, 925, 58, TEAL, 3))
    body.append(text(934, 63, "Traj+Veh+Curv", 14, TEAL, 700))
    save("smooth_world_model_ablation.svg", wrap(1140, 330, "World-Model Representation Ablation", "\n".join(body)))

    key_body = []
    key_charts = [
        ("Total objective", "wm/loss_total"),
        ("Trajectory prediction", "wm/loss_traj"),
    ]
    for i, (title, key) in enumerate(key_charts):
        key_body.append(chart(48 + i * 520, 68, 470, 240, title, [("Base", series(base, key), GRAY), ("Traj+Veh+Curv", series(vc, key), TEAL)], log=True))
    key_body.append(line(820, 38, 860, 38, GRAY, 3))
    key_body.append(text(870, 43, "Base", 14, GRAY, 700))
    key_body.append(line(820, 62, 860, 62, TEAL, 3))
    key_body.append(text(870, 67, "Traj+Veh+Curv", 14, TEAL, 700))
    save("smooth_world_model_key_losses.svg", wrap(1080, 350, "Phase-2 Key Losses", "\n".join(key_body)))


def build_failure():
    kl = split_longest(read_jsonl(ROOT / "meta_dreamer_pytorch" / "logs" / "kl_p2_training_log.jsonl"))
    sig = split_longest(read_jsonl(ROOT / "meta_dreamer_pytorch" / "logs" / "sigreg_p2_training_log.jsonl"))
    body = []
    body.append(chart(50, 70, 500, 260, "KL constraint saturation", [("KL", series(kl, "wm/kl_loss"), BLUE)], "KL loss", False))
    body.append(chart(610, 70, 500, 260, "Discrete SIGReg mismatch", [("SIGReg", series(sig, "wm/sigreg_loss") or series(sig, "wm/loss_dyn"), RED)], "SIGReg loss", False))
    save("smooth_latent_regularization_failures.svg", wrap(1160, 380, "Latent Regularization Failure Modes", "\n".join(body)))


def build_training():
    vc = split_longest(read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_vc_training_log.jsonl"))
    body = []
    charts = [("Total loss", "wm/loss_total"), ("Trajectory loss", "wm/loss_traj"), ("Vehicle relation", "wm/loss_vehicle")]
    for i, (title, key) in enumerate(charts):
        body.append(chart(28 + i * 370, 64, 340, 230, title, [("DF-Traj-VC", series(vc, key), TEAL)], log=True))
    save("smooth_p2_training_curves.svg", wrap(1140, 330, "Phase-2 World-Model Training Curves", "\n".join(body)))


def build_bc():
    base = read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "bc_traj_base_training_log.jsonl")
    vc = read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "bc_traj_vc_training_log.jsonl")
    body = chart(80, 70, 680, 260, "Historical BC loss", [("BC base", series(base, "bc_loss"), GRAY), ("BC traj VC", series(vc, "bc_loss"), BLUE)], "BC loss", False)
    body += line(560, 48, 598, 48, GRAY, 3) + text(606, 53, "BC base", 14, GRAY, 700)
    body += line(560, 70, 598, 70, BLUE, 3) + text(606, 75, "BC traj VC", 14, BLUE, 700)
    save("smooth_historical_bc.svg", wrap(840, 380, "Historical Offline BC Baseline", body))


def main():
    build_world_model()
    build_failure()
    build_training()
    build_bc()


if __name__ == "__main__":
    main()
