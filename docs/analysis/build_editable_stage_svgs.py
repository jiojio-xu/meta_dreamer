from __future__ import annotations

import html
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "outputs" / "tongji_stage_report_html" / "assets" / "figures"
DOC_FIG = ROOT / "docs" / "thesis_presentation_assets" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DOC_FIG.mkdir(parents=True, exist_ok=True)

NAVY = "#0b1f45"
TEAL = "#0f766e"
ORANGE = "#f97316"
BLUE = "#2563eb"
GRAY = "#64748b"
GRID = "#e5e7eb"


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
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
        if step is None:
            continue
        if prev is not None and step <= prev and cur:
            runs.append(cur)
            cur = []
        cur.append(row)
        prev = step
    if cur:
        runs.append(cur)
    return [r for r in runs if len(r) > 1]


def longest(path: Path) -> list[dict]:
    runs = split_runs(read_jsonl(path))
    return max(runs, key=len) if runs else []


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def line_points(rows: list[dict], key: str, box: tuple[float, float, float, float], log_y: bool = True) -> str:
    vals = [(float(r["global_step"]), r.get(key)) for r in rows if r.get(key) is not None]
    vals = [(x, float(y)) for x, y in vals if math.isfinite(float(y)) and float(y) > 0]
    if not vals:
        return ""
    x0, y0, w, h = box
    xs = [v[0] for v in vals]
    ys = [v[1] for v in vals]
    xmin, xmax = min(xs), max(xs)
    if log_y:
        ymin = max(min(ys), 1e-5)
        ymax = max(ys)
        lymin, lymax = math.log10(ymin), math.log10(ymax)
        if abs(lymax - lymin) < 1e-9:
            lymax += 1.0
    else:
        ymin, ymax = min(ys), max(ys)
        if abs(ymax - ymin) < 1e-9:
            ymax += 1.0
    keep = max(1, len(vals) // 240)
    pts = []
    for x, y in vals[::keep]:
        px = x0 + (x - xmin) / max(1e-9, xmax - xmin) * w
        if log_y:
            py = y0 + h - (math.log10(max(y, 1e-5)) - lymin) / (lymax - lymin) * h
        else:
            py = y0 + h - (y - ymin) / (ymax - ymin) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def txt(x: float, y: float, s: str, size: int = 22, color: str = NAVY, weight: int = 500,
        anchor: str = "start", extra: str = "") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}" font-family="Times New Roman, Microsoft YaHei, serif" {extra}>{esc(s)}</text>'
    )


def rect(x: float, y: float, w: float, h: float, stroke: str = NAVY, fill: str = "#ffffff",
         r: int = 10, sw: float = 2.0, extra: str = "") -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = NAVY) -> str:
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    head = 18.0
    half = 10.0
    bx, by = x2 - ux * head, y2 - uy * head
    p1 = (x2, y2)
    p2 = (bx + px * half, by + py * half)
    p3 = (bx - px * half, by - py * half)
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="6" '
        f'stroke-linecap="round"/>'
        f'<polygon points="{p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f} {p3[0]:.1f},{p3[1]:.1f}" fill="{color}"/>'
    )


def mini_axes(x: float, y: float, w: float, h: float) -> str:
    lines = [rect(x, y, w, h, "#dbe4ee", "#ffffff", 4, 1)]
    for i in range(1, 4):
        yy = y + h * i / 4
        lines.append(f'<line x1="{x}" y1="{yy}" x2="{x+w}" y2="{yy}" stroke="{GRID}" stroke-width="1"/>')
    for i in range(1, 4):
        xx = x + w * i / 4
        lines.append(f'<line x1="{xx}" y1="{y}" x2="{xx}" y2="{y+h}" stroke="{GRID}" stroke-width="1"/>')
    return "\n".join(lines)


def curve_panel_svg() -> str:
    base = longest(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_base_training_log.jsonl")
    vc = longest(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_vc_training_log.jsonl")
    panels = [
        ("Trajectory consistency", "wm/loss_traj"),
        ("Latent regularization", "wm/sigreg_deter+logits_loss"),
        ("Dynamics fit", "wm/loss_dyn"),
    ]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="310" viewBox="0 0 900 310">',
        '<rect width="900" height="310" fill="white"/>',
        txt(24, 34, "WandB Curves: Base vs Traj+Veh+Curv", 24, NAVY, 800),
        txt(715, 34, "Base", 18, GRAY, 700),
        '<line x1="670" y1="28" x2="705" y2="28" stroke="#64748b" stroke-width="4"/>',
        txt(715, 60, "Traj+Veh+Curv", 18, TEAL, 700),
        '<line x1="670" y1="54" x2="705" y2="54" stroke="#0f766e" stroke-width="4"/>',
    ]
    for i, (title, key) in enumerate(panels):
        x = 38 + i * 286
        y = 76
        out.append(txt(x, y - 12, title, 16, NAVY, 700))
        out.append(mini_axes(x, y, 240, 170))
        for rows, color in [(base, GRAY), (vc, TEAL)]:
            pts = line_points(rows, key, (x, y, 240, 170), True)
            if pts:
                out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>')
        out.append(txt(x + 120, y + 202, "Training step", 13, "#475569", 500, "middle"))
        out.append(txt(x - 16, y + 92, "Loss", 13, "#475569", 500, "middle", 'transform="rotate(-90 %.1f %.1f)"' % (x - 16, y + 92)))
    out.append("</svg>")
    return "\n".join(out)


def metric_case_svg() -> str:
    rows = [
        ("Merge Success", "1/1", 1.0, TEAL),
        ("Collision", "0/1", 0.0, ORANGE),
        ("Survival", "1/1", 1.0, BLUE),
    ]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="360" viewBox="0 0 720 360">',
        '<rect width="720" height="360" fill="white"/>',
        txt(28, 42, "Closed-Loop Metrics: loc6/rec79/t97", 26, NAVY, 800),
        txt(28, 73, "criterion: step >= merge_idx + 20, merge_idx = 59", 16, "#475569", 500),
    ]
    for i, (name, val, rate, color) in enumerate(rows):
        y = 112 + i * 76
        out.append(rect(34, y, 652, 54, "#dbe4ee", "#f8fafc", 8, 1.2))
        out.append(txt(56, y + 34, name, 19, NAVY, 700))
        out.append(f'<rect x="290" y="{y+18}" width="270" height="18" rx="3" fill="#e5e7eb"/>')
        out.append(f'<rect x="290" y="{y+18}" width="{270*rate:.1f}" height="18" rx="3" fill="{color}"/>')
        out.append(txt(620, y + 35, val, 19, color, 800, "middle"))
    out.append(txt(38, 330, "ExpH ep460 video: 160 frames; threshold frame: 79", 16, "#475569", 500))
    out.append("</svg>")
    return "\n".join(out)


def module_header(x: float, y: float, w: float, num: int, title: str, color: str) -> str:
    return "\n".join([
        f'<circle cx="{x+54}" cy="{y+48}" r="28" fill="{color}"/>',
        txt(x + 54, y + 58, str(num), 30, "white", 800, "middle"),
        txt(x + w / 2 + 22, y + 42, title.split("|")[0], 26, color, 800, "middle"),
        txt(x + w / 2 + 22, y + 73, title.split("|")[1] if "|" in title else "", 26, color, 800, "middle"),
    ])


def icon_cars(x: float, y: float) -> str:
    out = []
    colors = [TEAL, ORANGE, BLUE]
    for i, c in enumerate(colors):
        yy = y + i * 28
        out.append(f'<rect x="{x}" y="{yy}" width="34" height="16" rx="5" fill="{c}" stroke="{NAVY}" stroke-width="1.4"/>')
        out.append(f'<line x1="{x+42}" y1="{yy+8}" x2="{x+226}" y2="{y+42}" stroke="{c}" stroke-width="3" stroke-dasharray="8 8" fill="none"/>')
    out.append(f'<path d="M{x+210},{y+18} C{x+256},{y+10} {x+280},{y-5} {x+310},{y-38}" stroke="#111827" stroke-width="2" fill="none" stroke-dasharray="10 9"/>')
    out.append(f'<path d="M{x+210},{y+70} C{x+256},{y+82} {x+280},{y+95} {x+310},{y+128}" stroke="#111827" stroke-width="2" fill="none" stroke-dasharray="10 9"/>')
    return "\n".join(out)


def roadmap_svg() -> str:
    curve = curve_panel_svg()
    metric = metric_case_svg()
    (FIG / "editable_curve_comparison.svg").write_text(curve)
    (DOC_FIG / "editable_curve_comparison.svg").write_text(curve)
    (FIG / "closed_loop_current_case.svg").write_text(metric)
    (DOC_FIG / "closed_loop_current_case.svg").write_text(metric)

    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="960" viewBox="0 0 1800 960">',
        '<defs>',
        '<style>text{font-family:Inter,Arial,sans-serif}.small{font-size:16px;fill:#334155}.mid{font-size:20px;font-weight:700;fill:#0b1f45}</style>',
        '</defs>',
        '<rect width="1800" height="960" fill="#ffffff"/>',
        txt(900, 58, "Decoder-Free World Model for Highway Merge", 48, NAVY, 900, "middle"),
    ]
    cols = [(24, 92, 370, NAVY), (468, 92, 430, TEAL), (972, 92, 430, ORANGE), (1470, 92, 306, NAVY)]
    for x, y, w, c in cols:
        out.append(rect(x, y, w, 520, c, "#fbfdff", 16, 3))
    out.append(module_header(24, 92, 370, 1, "Data Construction", NAVY))
    out.append(module_header(468, 92, 430, 2, "Decoder-Free|World Model", TEAL))
    out.append(module_header(972, 92, 430, 3, "Online Policy|Learning", ORANGE))
    out.append(module_header(1470, 92, 306, 4, "Closed-Loop|Evaluation", NAVY))
    out += [arrow(408, 202, 454, 202), arrow(914, 202, 960, 202), arrow(1418, 202, 1458, 202)]

    # Data construction.
    x, y = 40, 170
    for i in range(3):
        out.append(rect(x, y + i * 132, 338, 110, NAVY, "#ffffff", 8, 1.8))
    out.append(icon_cars(76, 204))
    out.append(txt(250, 228, "exiD UAV Tracks", 18, NAVY, 800, "middle"))
    out.append(txt(278, 294, "UAV", 15, NAVY, 800, "middle"))
    out.append('<path d="M90,352 C145,330 215,330 324,318 M90,372 L326,372 M90,392 C156,392 220,410 326,430" fill="none" stroke="#111827" stroke-width="2"/>')
    out.append('<path d="M236,346 L300,318 L282,374 z" fill="#7cc7a5" stroke="#475569"/>')
    out.append(txt(214, 394, "Lanelet2 / OpenDRIVE", 19, NAVY, 800))
    for i, f in enumerate(["gt_2s.png", "gt_6s.png", "gt_10s.png"]):
        out.append(f'<image href="video_strips/{f}" x="{76+i*92}" y="480" width="82" height="82" preserveAspectRatio="xMidYMid slice"/>')
    out.append(txt(118, 464, "MetaDrive BEV Episodes", 15, NAVY, 600))
    out.append(txt(76, 586, "t", 15, NAVY, 500))
    out.append(txt(338, 586, "T", 15, NAVY, 500))
    out.append(arrow(94, 580, 350, 580))

    # World model.
    x, y = 486, 174
    labels = ["CNN Encoder", "RSSM Latent State", "Barlow Off-Diag", "SIGReg on Deter / Logits", "Phase / Traj Heads"]
    for i, lab in enumerate(labels):
        yy = y + i * 83
        out.append(rect(x, yy, 394, 68, TEAL, "#ffffff", 8, 1.8))
        out.append(txt(x + 312, yy + 42, lab, 18, "#111827", 700, "middle"))
    out.append('<g transform="translate(514 194)"><rect width="60" height="38" fill="#94a3b8"/><rect x="10" y="-8" width="60" height="38" fill="#64748b"/><rect x="20" y="-16" width="60" height="38" fill="#475569"/></g>')
    for i, h in enumerate([52, 44, 34, 22]):
        out.append(f'<rect x="{640+i*28}" y="{218-h}" width="18" height="{h}" fill="{TEAL}"/>')
    out.append('<path d="M520,294 C570,278 640,278 712,294" fill="none" stroke="#111827" stroke-width="2"/>')
    for cx in [530, 580, 708]:
        out.append(f'<circle cx="{cx}" cy="294" r="10" fill="white" stroke="#111827" stroke-width="2"/>')
    for i in range(6):
        for j in range(6):
            fill = "#111827" if i == j or (i + j) % 5 == 0 else "#e5e7eb"
            out.append(f'<rect x="{548+j*13}" y="{354+i*13}" width="12" height="12" fill="{fill}" stroke="#94a3b8" stroke-width=".5"/>')
    out.append(arrow(646, 394, 720, 394, "#111827"))
    for i, h in enumerate([34, 16, 26, 48, 10]):
        out.append(f'<rect x="{522+i*22}" y="{502-h}" width="12" height="{h}" fill="{[TEAL,GRAY,"#a3a85a",TEAL,GRAY][i]}"/>')
    for i, c in enumerate([ORANGE, TEAL, BLUE, GRAY]):
        out.append(f'<circle cx="{524+i*26}" cy="560" r="8" fill="{c}"/>')
    out.append('<path d="M640,570 C680,548 724,544 764,532" fill="none" stroke="#0f766e" stroke-width="3"/><path d="M640,584 C682,570 724,568 764,558" fill="none" stroke="#f97316" stroke-width="3" stroke-dasharray="7 7"/>')

    # Online learning.
    x, y = 992, 174
    online = ["GT Buffer Init", "Trajectory Manifold Prior", "Phase-Conditioned Action Reward"]
    for i, lab in enumerate(online):
        yy = y + i * 100
        out.append(rect(x, yy, 390, 78, ORANGE, "#ffffff", 8, 1.8))
        out.append(txt(x + 270, yy + 48, lab, 20, "#111827", 700, "middle"))
    out.append('<ellipse cx="1058" cy="202" rx="54" ry="14" fill="white" stroke="#111827" stroke-width="2"/><path d="M1004,202 v42 c0,8 108,8 108,0 v-42" fill="none" stroke="#111827" stroke-width="2"/><ellipse cx="1058" cy="244" rx="54" ry="14" fill="white" stroke="#111827" stroke-width="2"/>')
    for i, c in enumerate([ORANGE, ORANGE, TEAL, TEAL, BLUE, BLUE, GRAY, GRAY]):
        cx = 1020 + (i % 4) * 35
        cy = 306 + (i // 4) * 28
        out.append(f'<circle cx="{cx}" cy="{cy}" r="7" fill="{c}"/>')
    out.append('<path d="M1012,340 C1055,290 1128,288 1196,346" fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="8 8"/>')
    out.append('<path d="M1014,406 L1094,406" stroke="#0f766e" stroke-width="3"/><polygon points="1094,406 1078,397 1078,415" fill="#0f766e"/><text x="1124" y="411" fill="#16a34a" font-size="30" font-weight="800">✓</text>')
    out.append('<path d="M1014,442 L1094,442" stroke="#ef4444" stroke-width="3" stroke-dasharray="7 7"/><polygon points="1094,442 1078,433 1078,451" fill="#ef4444"/><text x="1124" y="449" fill="#ef4444" font-size="30" font-weight="800">×</text>')
    out.append(rect(992, 484, 390, 104, ORANGE, "#fffdfb", 8, 1.8, 'stroke-dasharray="8 7"'))
    out.append(rect(1018, 510, 78, 50, NAVY, "#e8f3ff", 8, 1.5))
    out.append(rect(1280, 510, 78, 50, NAVY, "#e8f3ff", 8, 1.5))
    out.append(txt(1057, 541, "Actor", 18, NAVY, 800, "middle"))
    out.append(txt(1319, 541, "Critic", 18, NAVY, 800, "middle"))
    out.append('<ellipse cx="1188" cy="536" rx="76" ry="38" fill="white" stroke="#111827" stroke-width="2" stroke-dasharray="8 6"/>')
    out.append(txt(1188, 532, "Imagination", 16, NAVY, 700, "middle"))
    out.append(txt(1188, 553, "(World Model)", 14, NAVY, 500, "middle"))
    out.append(arrow(1096, 536, 1110, 536, "#111827"))
    out.append(arrow(1264, 536, 1280, 536, "#111827"))

    # Evaluation.
    x, y = 1486, 174
    metrics = [("Merge\\nSuccess", "1/1", TEAL, 1.0), ("Collision", "0/1", ORANGE, 0.0), ("Survival", "1/1", BLUE, 1.0)]
    for i, (lab, val, c, rate) in enumerate(metrics):
        yy = y + i * 100
        out.append(rect(x, yy, 274, 82, NAVY, "#ffffff", 8, 1.8))
        for k, part in enumerate(lab.split("\\n")):
            out.append(txt(x + 24, yy + 32 + k * 22, part, 17, NAVY, 600))
        out.append(f'<rect x="{x+160}" y="{yy+18}" width="{22 + 70*rate}" height="48" fill="{c}" opacity=".92"/>')
        out.append(txt(x + 190, yy + 76, val, 14, NAVY, 500, "middle"))
        out.append(txt(x + 236, yy + 40, "video", 12, "#475569", 500, "middle"))
        out.append(txt(x + 236, yy + 56, "case", 12, "#475569", 500, "middle"))
    out.append(rect(x, 474, 274, 116, NAVY, "#ffffff", 8, 1.8))
    out.append(txt(x + 24, 506, "BEV Video", 17, NAVY, 700))
    for i, f in enumerate(["exph_2s.png", "exph_6s.png", "exph_10s.png"]):
        out.append(f'<image href="video_strips/{f}" x="{x+42+i*64}" y="526" width="54" height="54" preserveAspectRatio="xMidYMid slice"/>')
    out.append(txt(x + 236, 560, "...", 20, NAVY, 700, "middle"))

    # Evidence band.
    out.append(rect(22, 632, 1756, 292, NAVY, "#ffffff", 16, 2, 'stroke-dasharray="10 8"'))
    out.append(rect(38, 650, 114, 36, NAVY, NAVY, 6, 0))
    out.append(txt(95, 674, "Evidence", 18, "white", 800, "middle"))
    out.append(rect(164, 652, 640, 246, "#dbe4ee", "#ffffff", 8, 1.5))
    out.append('<image href="editable_curve_comparison.svg" x="180" y="668" width="608" height="210" preserveAspectRatio="xMidYMid meet"/>')
    out.append(rect(824, 652, 360, 246, NAVY, "#ffffff", 8, 1.5))
    out.append(txt(1004, 688, "Ablation Table", 22, NAVY, 800, "middle"))
    out.append('<line x1="854" y1="720" x2="1154" y2="720" stroke="#cbd5e1"/>')
    table_x = [870, 976, 1066, 1132]
    for j, h in enumerate(["Model", "Success", "Coll.", "Surv."]):
        out.append(txt(table_x[j], 746, h, 15, NAVY, 700))
    vals = [["ExpH ep460", "1/1", "0/1", "1/1"], ["criterion", "merge", "no", "alive"]]
    for i, row in enumerate(vals):
        yy = 780 + i * 38
        out.append(f'<rect x="852" y="{yy-24}" width="304" height="34" fill="{["#f1f5f9","#ffffff"][i%2]}"/>')
        for j, v in enumerate(row):
            out.append(txt(table_x[j], yy, v, 14, TEAL if i == 0 and j > 0 else NAVY, 700 if i == 0 else 500))
    out.append(txt(860, 864, "step >= merge_idx + 20; merge_idx = 59", 14, "#475569", 500))
    out.append(rect(1208, 652, 540, 246, NAVY, "#ffffff", 8, 1.5))
    out.append(txt(1478, 688, "GT vs ExpH Video", 22, NAVY, 800, "middle"))
    out.append(txt(1240, 758, "GT", 16, NAVY, 700))
    out.append(txt(1232, 836, "ExpH", 16, NAVY, 700))
    for i, f in enumerate(["gt_2s.png", "gt_6s.png", "gt_10s.png", "gt_14s.png"]):
        out.append(f'<image href="video_strips/{f}" x="{1292+i*86}" y="716" width="66" height="66" preserveAspectRatio="xMidYMid slice"/>')
    for i, f in enumerate(["exph_2s.png", "exph_6s.png", "exph_10s.png", "exph_14s.png"]):
        out.append(f'<image href="video_strips/{f}" x="{1292+i*86}" y="794" width="66" height="66" preserveAspectRatio="xMidYMid slice"/>')
    out.append(txt(1650, 756, "...", 22, NAVY, 700))
    out.append(arrow(1282, 876, 1696, 876, "#111827"))
    out.append(txt(1276, 900, "t", 18, NAVY, 500))
    out.append(txt(1704, 900, "T", 18, NAVY, 500))
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    svg = roadmap_svg()
    for out in [FIG / "technical_roadmap_editable.svg", DOC_FIG / "technical_roadmap_editable.svg"]:
        out.write_text(svg)
    print(FIG / "technical_roadmap_editable.svg")
    print(FIG / "editable_curve_comparison.svg")
    print(FIG / "closed_loop_current_case.svg")


if __name__ == "__main__":
    main()
