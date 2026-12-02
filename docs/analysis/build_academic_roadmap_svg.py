from __future__ import annotations

import html
import json
import math
import base64
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "tongji_stage_report_html" / "assets" / "figures"
DOC_OUT = ROOT / "docs" / "thesis_presentation_assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DOC_OUT.mkdir(parents=True, exist_ok=True)
REF_IMAGE = Path("/var/folders/jf/_ld0jbvj0hsck1s_61cfrxwr0000gn/T/codex-clipboard-bab13e8c-b99d-4795-a45a-8e36dccea5ac.png")
CROP_DIR = OUT / "reference_crops"
DOC_CROP_DIR = DOC_OUT / "reference_crops"

NAVY = "#0b1f45"
NAVY2 = "#14335f"
TEAL = "#0f766e"
TEAL2 = "#14a38b"
ORANGE = "#f97316"
BLUE = "#2563eb"
GRAY = "#64748b"
LIGHT = "#f8fbff"
GRID = "#e7edf4"
INK = "#111827"

CROPS = {
    "data_uav": (30, 150, 382, 285),
    "data_lanelet": (30, 288, 382, 424),
    "data_bev": (30, 428, 382, 598),
    "wm_cnn": (452, 150, 842, 238),
    "wm_rssm": (452, 239, 842, 322),
    "wm_barlow": (452, 324, 842, 407),
    "wm_sigreg": (452, 408, 842, 492),
    "wm_heads": (452, 493, 842, 578),
    "online_buffer": (905, 150, 1300, 236),
    "online_prior": (905, 239, 1300, 323),
    "online_reward": (905, 326, 1300, 420),
    "online_actor": (905, 448, 1300, 578),
    "eval_video": (1396, 470, 1694, 590),
}

CROP_INSETS = {
    name: (8, 8, 8, 8)
    for name in CROPS
}
CROP_INSETS.update({
    "data_bev": (9, 9, 9, 9),
    "online_actor": (9, 9, 9, 9),
    "eval_video": (7, 7, 7, 7),
})


def ensure_reference_crops() -> set[str]:
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    DOC_CROP_DIR.mkdir(parents=True, exist_ok=True)
    if not REF_IMAGE.exists():
        return set()
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return set()
    image = Image.open(REF_IMAGE)
    made: set[str] = set()
    for name, box in CROPS.items():
        left, top, right, bottom = box
        inset = CROP_INSETS.get(name, (0, 0, 0, 0))
        crop = image.crop((left + inset[0], top + inset[1], right - inset[2], bottom - inset[3]))
        draw = ImageDraw.Draw(crop)
        edge = 7
        draw.rectangle((0, 0, crop.width, edge), fill="white")
        draw.rectangle((0, crop.height - edge, crop.width, crop.height), fill="white")
        draw.rectangle((0, 0, edge, crop.height), fill="white")
        draw.rectangle((crop.width - edge, 0, crop.width, crop.height), fill="white")
        for folder in [CROP_DIR, DOC_CROP_DIR]:
            crop.save(folder / f"{name}.png")
        made.add(name)
    return made


def ref_image(name: str, x: float, y: float, w: float, h: float) -> str:
    href = image_data_uri(CROP_DIR / f"{name}.png") or f"reference_crops/{name}.png"
    return (
        f'<image href="{href}" x="{x:.1f}" y="{y:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="xMidYMid meet"/>'
    )


def real_frame(name: str, x: float, y: float, w: float, h: float) -> str:
    href = image_data_uri(OUT / "video_strips" / name) or f"video_strips/{name}"
    return (
        f'<image href="{href}" x="{x:.1f}" y="{y:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="xMidYMid slice"/>'
    )


def image_data_uri(path_: Path) -> str:
    if not path_.exists():
        return ""
    mime = "image/png" if path_.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(path_.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def crop_card(card_id: str, crop_name: str, x: float, y: float, w: float, h: float,
              stroke: str = NAVY) -> str:
    out = [f'<g id="{card_id}" class="movable crop-card">']
    out.append(rect(x, y, w, h, stroke, "#fff", 8, 1.7))
    out.append(ref_image(crop_name, x + 8, y + 8, w - 16, h - 16))
    out.append("</g>")
    return "\n".join(out)


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def longest_run(rows: list[dict], key: str = "global_step") -> list[dict]:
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
    return max(runs, key=len) if runs else []


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def text(x: float, y: float, body: str, size: int = 20, color: str = NAVY, weight: int = 500,
         anchor: str = "start", cls: str = "", extra: str = "") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}" class="{cls}" font-family="Times New Roman, Microsoft YaHei, serif" {extra}>{esc(body)}</text>'
    )


def rect(x: float, y: float, w: float, h: float, stroke: str = NAVY, fill: str = "#fff",
         r: float = 8, sw: float = 2, extra: str = "") -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r:.1f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'
    )


def line(x1: float, y1: float, x2: float, y2: float, color: str = INK, sw: float = 2,
         extra: str = "") -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round" {extra}/>'
    )


def path(d: str, color: str = INK, sw: float = 2, fill: str = "none", extra: str = "") -> str:
    return f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" {extra}/>'


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = NAVY, sw: float = 7) -> str:
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    head, half = 22, 12
    bx, by = x2 - ux * head, y2 - uy * head
    pts = [
        (x2, y2),
        (bx + px * half, by + py * half),
        (bx - px * half, by - py * half),
    ]
    return (
        line(x1, y1, bx, by, color, sw)
        + f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{color}"/>'
    )


def panel(x: float, y: float, w: float, h: float, color: str, title: str, number: int) -> str:
    title_lines = title.split("|")
    out = [f'<g id="module-{number}" class="movable module">']
    out.append(rect(x, y, w, h, color, LIGHT, 16, 3))
    out.append(f'<circle cx="{x + 46:.1f}" cy="{y + 48:.1f}" r="28" fill="{color}"/>')
    out.append(text(x + 46, y + 59, str(number), 31, "#fff", 850, "middle"))
    out.append(text(x + w / 2 + 30, y + 42, title_lines[0], 26, color, 850, "middle"))
    if len(title_lines) > 1:
        out.append(text(x + w / 2 + 30, y + 72, title_lines[1], 26, color, 850, "middle"))
    out.append("</g>")
    return "\n".join(out)


def car(x: float, y: float, w: float = 36, h: float = 17, color: str = TEAL,
        angle: float = 0, id_: str = "") -> str:
    transform = f' transform="rotate({angle:.1f} {x + w / 2:.1f} {y + h / 2:.1f})"' if angle else ""
    gid = f' id="{id_}"' if id_ else ""
    return (
        f'<g{gid}{transform}>'
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="5" fill="{color}" stroke="{NAVY}" stroke-width="1.4"/>'
        f'<rect x="{x + w * .18:.1f}" y="{y + h * .18:.1f}" width="{w * .24:.1f}" height="{h * .64:.1f}" rx="2" fill="#dbeafe" opacity=".75"/>'
        f'<rect x="{x + w * .60:.1f}" y="{y + h * .18:.1f}" width="{w * .22:.1f}" height="{h * .64:.1f}" rx="2" fill="#dbeafe" opacity=".75"/>'
        "</g>"
    )


def drone(cx: float, cy: float, s: float = 1.0) -> str:
    r = 12 * s
    out = [f'<g id="icon-drone" class="movable" stroke="{NAVY}" stroke-width="{2*s:.1f}" fill="none">']
    out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{6*s:.1f}" fill="{NAVY}" opacity=".12"/>')
    for dx, dy in [(-26, -18), (26, -18), (-26, 18), (26, 18)]:
        out.append(line(cx, cy, cx + dx * s, cy + dy * s, NAVY, 2 * s))
        out.append(f'<circle cx="{cx + dx * s:.1f}" cy="{cy + dy * s:.1f}" r="{r:.1f}"/>')
        out.append(line(cx + (dx - 8) * s, cy + dy * s, cx + (dx + 8) * s, cy + dy * s, NAVY, 1.6 * s))
    out.append("</g>")
    return "\n".join(out)


def bev_frame(x: float, y: float, w: float, h: float, ego_x: float = .42, ego_y: float = .68,
              other_shift: float = 0, name: str = "") -> str:
    gid = f' id="{name}"' if name else ""
    out = [f'<g{gid} class="movable bev-frame">']
    out.append(rect(x, y, w, h, "#cbd5e1", "#ecfdf5", 4, 1))
    out.append(f'<clipPath id="clip-{name or int(x)}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4"/></clipPath>')
    out.append(f'<g clip-path="url(#clip-{name or int(x)})">')
    out.append(f'<rect x="{x + w*.30:.1f}" y="{y - h*.05:.1f}" width="{w*.38:.1f}" height="{h*1.2:.1f}" fill="#8b9298"/>')
    for k in range(4):
        yy = y + 8 + k * h / 4
        out.append(line(x + w * .49, yy, x + w * .49, yy + h / 8, "#f8fafc", 2, 'stroke-dasharray="6 7"'))
    out.append(path(
        f"M{x + w*.06:.1f},{y + h*.95:.1f} C{x + w*.30:.1f},{y + h*.80:.1f} {x + w*.36:.1f},{y + h*.52:.1f} {x + w*.64:.1f},{y + h*.36:.1f}",
        "#f8fafc", 5))
    out.append(path(
        f"M{x + w*.04:.1f},{y + h*1.02:.1f} C{x + w*.28:.1f},{y + h*.84:.1f} {x + w*.40:.1f},{y + h*.62:.1f} {x + w*.72:.1f},{y + h*.45:.1f}",
        "#334155", 1.4, "none", 'stroke-dasharray="7 6"'))
    out.append(car(x + w * ego_x, y + h * ego_y, w * .13, h * .12, BLUE, -82))
    out.append(car(x + w * (.46 + other_shift), y + h * .28, w * .13, h * .12, ORANGE, -82))
    out.append(car(x + w * .21, y + h * .55, w * .13, h * .12, TEAL, -82))
    out.append("</g></g>")
    return "\n".join(out)


def highway_tracks(x: float, y: float, w: float, h: float) -> str:
    out = [f'<g id="data-uav-tracks" class="movable">']
    out.append(rect(x, y, w, h, NAVY, "#fff", 8, 1.8))
    for k in range(4):
        yy = y + 22 + k * 26
        out.append(line(x + 18, yy, x + w - 28, yy, "#9ca3af", 1.4, 'stroke-dasharray="9 10"'))
    starts = [(x + 50, y + 40, TEAL), (x + 50, y + 67, ORANGE), (x + 50, y + 94, BLUE)]
    for sx, sy, c in starts:
        out.append(car(sx, sy - 8, 34, 15, c))
        out.append(path(f"M{sx + 42:.1f},{sy:.1f} C{x + 150:.1f},{sy - 18:.1f} {x + 220:.1f},{y + 52:.1f} {x + w - 98:.1f},{y + 72:.1f}", c, 2.3, "none", 'stroke-dasharray="8 7"'))
    out.append(path(f"M{x + w - 174:.1f},{y + 16:.1f} C{x + w - 124:.1f},{y + 40:.1f} {x + w - 94:.1f},{y + 56:.1f} {x + w - 46:.1f},{y + 72:.1f}", "#111827", 1.5, "none", 'stroke-dasharray="8 8"'))
    out.append(path(f"M{x + w - 190:.1f},{y + 126:.1f} C{x + w - 122:.1f},{y + 105:.1f} {x + w - 90:.1f},{y + 88:.1f} {x + w - 46:.1f},{y + 72:.1f}", "#111827", 1.5, "none", 'stroke-dasharray="8 8"'))
    out.append(text(x + w - 112, y + 44, "exiD UAV Tracks", 19, NAVY, 800, "middle"))
    out.append(drone(x + w - 54, y + 74, .62))
    out.append("</g>")
    return "\n".join(out)


def lanelet_map(x: float, y: float, w: float, h: float) -> str:
    out = [f'<g id="data-lanelet-map" class="movable">']
    out.append(rect(x, y, w, h, NAVY, "#fff", 8, 1.8))
    out.append(path(f"M{x + 28:.1f},{y + 62:.1f} C{x + 102:.1f},{y + 38:.1f} {x + 210:.1f},{y + 36:.1f} {x + w - 36:.1f},{y + 22:.1f}", INK, 1.8))
    out.append(path(f"M{x + 28:.1f},{y + 82:.1f} L{x + w - 52:.1f},{y + 82:.1f}", INK, 1.8))
    out.append(path(f"M{x + 28:.1f},{y + 102:.1f} C{x + 102:.1f},{y + 102:.1f} {x + 196:.1f},{y + 116:.1f} {x + w - 36:.1f},{y + 128:.1f}", INK, 1.8))
    out.append(path(f"M{x + 155:.1f},{y + 82:.1f} L{x + 236:.1f},{y + 42:.1f} L{x + 214:.1f},{y + 86:.1f} Z", "#475569", 1.4, "#9bd3b6"))
    out.append(path(f"M{x + 178:.1f},{y + 78:.1f} C{x + 230:.1f},{y + 56:.1f} {x + 246:.1f},{y + 40:.1f} {x + 286:.1f},{y + 26:.1f}", "#9ca3af", 1.2, "none", 'stroke-dasharray="8 7"'))
    out.append(text(x + 262, y + 91, "Lanelet2 /", 18, NAVY, 800, "middle"))
    out.append(text(x + 262, y + 115, "OpenDRIVE", 18, NAVY, 800, "middle"))
    out.append("</g>")
    return "\n".join(out)


def data_bev_sequence(x: float, y: float, w: float, h: float) -> str:
    out = [f'<g id="data-bev-episodes" class="movable">']
    out.append(rect(x, y, w, h, NAVY, "#fff", 8, 1.8))
    out.append(text(x + 194, y + 31, "MetaDrive BEV Episodes", 19, NAVY, 800, "middle"))
    for i in range(3):
        out.append(bev_frame(x + 28 + i * 92, y + 46, 78, 66, .42 + i * .04, .66 - i * .05, .04 * i, f"data-bev-{i}"))
    out.append(text(x + 304, y + 82, "...", 18, NAVY, 700, "middle"))
    out.append(text(x + 35, y + 128, "t", 16, NAVY, 500))
    out.append(arrow(x + 58, y + 124, x + w - 38, y + 124, INK, 3.2))
    out.append(text(x + w - 29, y + 128, "T", 16, NAVY, 500))
    out.append("</g>")
    return "\n".join(out)


def cnn_stack(x: float, y: float) -> str:
    out = [f'<g id="wm-cnn-icon" class="movable">']
    for i, c in enumerate(["#94a3b8", "#64748b", "#475569"]):
        out.append(f'<rect x="{x + i*14:.1f}" y="{y - i*7:.1f}" width="72" height="46" fill="{c}" opacity=".92"/>')
        out.append(path(f"M{x + 8 + i*14:.1f},{y + 34 - i*7:.1f} L{x + 66 + i*14:.1f},{y + 12 - i*7:.1f}", "#e2e8f0", 1.2, "none", 'stroke-dasharray="5 5"'))
    for i, h in enumerate([58, 50, 39, 29]):
        out.append(f'<rect x="{x + 146 + i*28:.1f}" y="{y + 48 - h:.1f}" width="18" height="{h}" fill="{TEAL}" opacity=".97"/>')
    out.append(arrow(x + 94, y + 22, x + 132, y + 22, INK, 2.6))
    out.append("</g>")
    return "\n".join(out)


def rssm_icon(x: float, y: float) -> str:
    out = [f'<g id="wm-rssm-icon" class="movable">']
    out.append(rect(x, y, 188, 46, "#111827", "#fff", 7, 1.5))
    for i, lab in enumerate(["h1", "h2", "...", "hT"]):
        cx = x + 26 + i * 48
        if lab == "...":
            out.append(text(cx, y + 29, lab, 18, INK, 700, "middle"))
        else:
            out.append(f'<circle cx="{cx:.1f}" cy="{y + 19:.1f}" r="10" fill="#fff" stroke="{INK}" stroke-width="1.7"/>')
            out.append(text(cx, y + 39, lab, 12, INK, 600, "middle", extra='font-style="italic"'))
    out.append("</g>")
    return "\n".join(out)


def matrix_icon(x: float, y: float) -> str:
    out = [f'<g id="wm-barlow-matrix" class="movable">']
    for r in range(6):
        for c in range(6):
            diag = abs(r - c) <= 0
            off = (r + c) % 5 == 0
            fill = "#111827" if diag else ("#94a3b8" if off else "#edf2f7")
            out.append(f'<rect x="{x + c*14:.1f}" y="{y + r*14:.1f}" width="13" height="13" fill="{fill}" stroke="#cbd5e1" stroke-width=".6"/>')
    out.append(arrow(x + 112, y + 42, x + 190, y + 42, INK, 2.5))
    out.append("</g>")
    return "\n".join(out)


def histogram_icon(x: float, y: float) -> str:
    out = [f'<g id="wm-sigreg-bars" class="movable">']
    vals = [40, 18, 28, 54, 14, 35, 16, 48, 27, 60, 12]
    colors = [TEAL, GRAY, "#a3a85a", TEAL, GRAY, TEAL, GRAY, TEAL, "#a3a85a", GRAY, "#a3a85a"]
    for i, v in enumerate(vals):
        x0 = x + i * 15
        out.append(f'<rect x="{x0:.1f}" y="{y + 60 - v:.1f}" width="9" height="{v}" fill="{colors[i]}" opacity=".95"/>')
        if i == 4:
            out.append(line(x0 + 24, y + 2, x0 + 24, y + 64, INK, 1.2, 'stroke-dasharray="6 6"'))
    out.append("</g>")
    return "\n".join(out)


def heads_icon(x: float, y: float) -> str:
    out = [f'<g id="wm-heads-icon" class="movable">']
    out.append(rect(x, y, 106, 58, "#cbd5e1", "#fff", 7, 1.2))
    out.append(text(x + 53, y + 18, "Phase Head", 12, NAVY, 700, "middle"))
    for i, c in enumerate([ORANGE, TEAL, BLUE, GRAY]):
        out.append(f'<circle cx="{x + 18 + i*20:.1f}" cy="{y + 40:.1f}" r="7.2" fill="{c}"/>')
    out.append(rect(x + 120, y, 116, 58, "#cbd5e1", "#fff", 7, 1.2))
    out.append(text(x + 178, y + 18, "Traj Head", 12, NAVY, 700, "middle"))
    out.append(path(f"M{x + 134:.1f},{y + 44:.1f} C{x + 160:.1f},{y + 30:.1f} {x + 190:.1f},{y + 26:.1f} {x + 222:.1f},{y + 18:.1f}", TEAL, 2))
    out.append(path(f"M{x + 134:.1f},{y + 50:.1f} C{x + 160:.1f},{y + 42:.1f} {x + 190:.1f},{y + 38:.1f} {x + 222:.1f},{y + 32:.1f}", ORANGE, 2, "none", 'stroke-dasharray="6 5"'))
    out.append(path(f"M{x + 134:.1f},{y + 34:.1f} C{x + 160:.1f},{y + 22:.1f} {x + 190:.1f},{y + 18:.1f} {x + 222:.1f},{y + 10:.1f}", BLUE, 2, "none", 'stroke-dasharray="6 5"'))
    out.append("</g>")
    return "\n".join(out)


def world_model(x: float, y: float, w: float) -> str:
    rows = [
        ("CNN Encoder", cnn_stack, 0),
        ("RSSM Latent State", rssm_icon, 1),
        ("Barlow Off-Diag", matrix_icon, 2),
        ("SIGReg on Deter / Logits", histogram_icon, 3),
        ("Phase / Traj Heads", heads_icon, 4),
    ]
    out = [f'<g id="world-model-details" class="movable">']
    for label, icon, i in rows:
        yy = y + i * 82
        out.append(rect(x, yy, w, 68, TEAL, "#fff", 8, 1.6))
        out.append(icon(x + 26, yy + 12))
        label_size = 20 if i not in [3, 4] else 17
        out.append(text(x + w - 24, yy + 42, label, label_size, INK, 760, "end"))
    out.append("</g>")
    return "\n".join(out)


def database_icon(x: float, y: float) -> str:
    return (
        f'<g id="online-gt-buffer" class="movable">'
        f'<ellipse cx="{x + 58:.1f}" cy="{y + 19:.1f}" rx="58" ry="17" fill="#fff" stroke="{INK}" stroke-width="2"/>'
        f'<path d="M{x:.1f},{y + 19:.1f} v48 c0,11 116,11 116,0 v-48" fill="none" stroke="{INK}" stroke-width="2"/>'
        f'<ellipse cx="{x + 58:.1f}" cy="{y + 67:.1f}" rx="58" ry="17" fill="#fff" stroke="{INK}" stroke-width="2"/>'
        f'</g>'
    )


def manifold_icon(x: float, y: float) -> str:
    out = [f'<g id="online-manifold-prior" class="movable">']
    pts = [(8, 42, ORANGE), (30, 28, ORANGE), (72, 20, TEAL), (116, 32, TEAL), (36, 62, BLUE), (78, 66, BLUE), (122, 58, GRAY), (156, 36, GRAY)]
    out.append(path(f"M{x + 4:.1f},{y + 64:.1f} C{x + 54:.1f},{y - 8:.1f} {x + 126:.1f},{y - 4:.1f} {x + 176:.1f},{y + 66:.1f}", "#94a3b8", 2, "none", 'stroke-dasharray="8 7"'))
    out.append(path(f"M{x + 10:.1f},{y + 36:.1f} C{x + 72:.1f},{y + 84:.1f} {x + 118:.1f},{y - 8:.1f} {x + 174:.1f},{y + 46:.1f}", "#94a3b8", 2, "none", 'stroke-dasharray="8 7"'))
    for dx, dy, c in pts:
        out.append(f'<circle cx="{x + dx:.1f}" cy="{y + dy:.1f}" r="7" fill="{c}"/>')
    out.append("</g>")
    return "\n".join(out)


def reward_icon(x: float, y: float) -> str:
    out = [f'<g id="online-phase-reward" class="movable">']
    out.append(path(f"M{x:.1f},{y + 56:.1f} C{x + 42:.1f},{y + 50:.1f} {x + 76:.1f},{y + 20:.1f} {x + 136:.1f},{y + 16:.1f}", "#cbd5e1", 8))
    out.append(car(x + 16, y + 36, 32, 15, BLUE, -8))
    out.append(car(x + 114, y + 20, 32, 15, ORANGE, -8))
    out.append(path(f"M{x + 50:.1f},{y + 44:.1f} C{x + 82:.1f},{y + 30:.1f} {x + 98:.1f},{y + 24:.1f} {x + 126:.1f},{y + 24:.1f}", TEAL, 2.5, "none", 'stroke-dasharray="7 6"'))
    out.append(path(f"M{x + 56:.1f},{y + 64:.1f} C{x + 88:.1f},{y + 66:.1f} {x + 104:.1f},{y + 66:.1f} {x + 132:.1f},{y + 66:.1f}", "#ef4444", 2.5, "none", 'stroke-dasharray="7 6"'))
    out.append(text(x + 82, y + 13, "✓", 29, "#16a34a", 850, "middle"))
    out.append(text(x + 92, y + 76, "×", 28, "#ef4444", 850, "middle"))
    out.append("</g>")
    return "\n".join(out)


def actor_critic(x: float, y: float, w: float) -> str:
    out = [f'<g id="actor-critic-imagination" class="movable">']
    out.append(rect(x, y, w, 102, ORANGE, "#fffdfb", 8, 1.6, 'stroke-dasharray="8 7"'))
    out.append(rect(x + 20, y + 30, 82, 52, NAVY, "#e8f3ff", 8, 1.3))
    out.append(rect(x + w - 102, y + 30, 82, 52, NAVY, "#e8f3ff", 8, 1.3))
    out.append(text(x + 61, y + 56, "Actor", 17, NAVY, 800, "middle"))
    out.append(text(x + 61, y + 75, "(π)", 14, NAVY, 700, "middle"))
    out.append(text(x + w - 61, y + 56, "Critic", 17, NAVY, 800, "middle"))
    out.append(text(x + w - 61, y + 75, "(V)", 14, NAVY, 700, "middle"))
    out.append(f'<ellipse cx="{x + w/2:.1f}" cy="{y + 56:.1f}" rx="80" ry="39" fill="#fff" stroke="{INK}" stroke-width="2" stroke-dasharray="8 6"/>')
    out.append(text(x + w / 2, y + 52, "Imagination", 15, NAVY, 760, "middle"))
    out.append(text(x + w / 2, y + 72, "(World Model)", 13, NAVY, 600, "middle"))
    out.append(path(f"M{x + 104:.1f},{y + 48:.1f} C{x + 144:.1f},{y + 18:.1f} {x + w - 144:.1f},{y + 18:.1f} {x + w - 104:.1f},{y + 48:.1f}", INK, 2))
    out.append(path(f"M{x + w - 104:.1f},{y + 76:.1f} C{x + w - 144:.1f},{y + 106:.1f} {x + 144:.1f},{y + 106:.1f} {x + 104:.1f},{y + 76:.1f}", INK, 2))
    out.append("</g>")
    return "\n".join(out)


def online_learning(x: float, y: float, w: float) -> str:
    out = [f'<g id="online-learning-details" class="movable">']
    rows = [
        ("GT Buffer|Init", database_icon),
        ("Trajectory Manifold|Prior", manifold_icon),
        ("Phase-Conditioned|Action Reward", reward_icon),
    ]
    for i, (label, icon) in enumerate(rows):
        yy = y + i * 98
        out.append(rect(x, yy, w, 78, ORANGE, "#fff", 8, 1.6))
        out.append(icon(x + 34, yy + 10))
        a, b = label.split("|")
        out.append(text(x + w - 42, yy + 33, a, 20, INK, 760, "end"))
        out.append(text(x + w - 42, yy + 57, b, 20, INK, 760, "end"))
    out.append(actor_critic(x, y + 314, w))
    out.append(arrow(x + 76, y + 280, x + 76, y + 314, INK, 3))
    out.append(arrow(x + w - 76, y + 280, x + w - 76, y + 314, INK, 3))
    out.append("</g>")
    return "\n".join(out)


def metric_card(x: float, y: float, w: float, title: str, bars: list[tuple[str, float, str]]) -> str:
    out = [rect(x, y, w, 82, NAVY, "#fff", 8, 1.6), text(x + 24, y + 35, title, 18, NAVY, 760)]
    bx = x + w - 116
    for i, (_, val, color) in enumerate(bars):
        h = 44 * val + 4
        out.append(f'<rect x="{bx + i*32:.1f}" y="{y + 64 - h:.1f}" width="18" height="{h:.1f}" fill="{color}" stroke="{INK}" stroke-width=".7"/>')
    return "\n".join(out)


def metric_compare_card(x: float, y: float, w: float, title: str, before: float, ours: float,
                        unit: str = "%", lower_better: bool = False) -> str:
    color = ORANGE if lower_better else TEAL
    out = [f'<g class="movable metric-compare-card">']
    out.append(rect(x, y, w, 82, NAVY, "#fff", 8, 1.6))
    out.append(text(x + 20, y + 31, title, 16, NAVY, 760))
    out.append(text(x + 20, y + 58, f"{before:g}{unit} → {ours:g}{unit}", 13, "#475569", 650))
    bx = x + w - 100
    scale = 100 if unit == "%" else max(before, ours, 1)
    for i, (name, val, c) in enumerate([("Before", before, GRAY), ("Ours", ours, color)]):
        h = max(4, 48 * val / scale)
        out.append(f'<rect x="{bx + i*38:.1f}" y="{y + 64 - h:.1f}" width="22" height="{h:.1f}" fill="{c}" stroke="{INK}" stroke-width=".7"/>')
        out.append(text(bx + i * 38 + 11, y + 76, name[0], 10, NAVY, 700, "middle"))
    out.append("</g>")
    return "\n".join(out)


def film_strip(x: float, y: float, w: float, h: float) -> str:
    out = [f'<g id="film-strip-vector" class="movable">']
    out.append(rect(x, y, w, h, NAVY, "#fff", 8, 1.6))
    out.append(text(x + 24, y + 30, "BEV Video", 18, NAVY, 760))
    out.append(f'<rect x="{x + 28:.1f}" y="{y + 48:.1f}" width="{w - 56:.1f}" height="{h - 68:.1f}" fill="#111827"/>')
    for k in range(9):
        out.append(f'<rect x="{x + 42 + k*28:.1f}" y="{y + 56:.1f}" width="14" height="6" fill="#f8fafc"/>')
        out.append(f'<rect x="{x + 42 + k*28:.1f}" y="{y + h - 26:.1f}" width="14" height="6" fill="#f8fafc"/>')
    for i, frame in enumerate(["exph_2s.png", "exph_6s.png", "exph_10s.png", "exph_14s.png"]):
        out.append(real_frame(frame, x + 44 + i * 60, y + 70, 50, 50))
    out.append(text(x + w - 48, y + 102, "...", 22, NAVY, 850, "middle"))
    out.append("</g>")
    return "\n".join(out)


def evaluation(x: float, y: float, w: float) -> str:
    out = [f'<g id="closed-loop-details" class="movable">']
    out.append(metric_compare_card(x, y, w, "Merge Success", 0, 98.5))
    out.append(metric_compare_card(x, y + 100, w, "Collision", 21.0, 10.2, lower_better=True))
    out.append(metric_compare_card(x, y + 200, w, "Survival", 79.0, 88.3))
    out.append(film_strip(x, y + 300, w, 126))
    out.append("</g>")
    return "\n".join(out)


def points_for(rows: list[dict], key: str) -> list[tuple[float, float]]:
    pts = []
    for r in rows:
        y = r.get(key)
        if y is None:
            continue
        y = float(y)
        if y > 0 and math.isfinite(y):
            pts.append((float(r["global_step"]), y))
    return pts


def polyline_for(series: list[tuple[float, float]], box: tuple[float, float, float, float],
                 xspan: tuple[float, float], yspan: tuple[float, float],
                 log_y: bool = True, do_smooth: bool = True) -> str:
    if not series:
        return ""
    x0, y0, w, h = box
    xmin, xmax = xspan
    ymin, ymax = yspan
    keep = max(1, len(series) // 180)
    if do_smooth:
        series = smooth_series(series, max(3, min(11, len(series) // 20 or 3)))
    pts = []
    for x, y in series[::keep]:
        px = x0 + (x - xmin) / max(xmax - xmin, 1e-9) * w
        if log_y:
            yy = math.log10(max(y, ymin))
            lymin, lymax = math.log10(ymin), math.log10(ymax)
            py = y0 + h - (yy - lymin) / max(lymax - lymin, 1e-9) * h
        else:
            py = y0 + h - (y - ymin) / max(ymax - ymin, 1e-9) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def smooth_series(series: list[tuple[float, float]], window: int) -> list[tuple[float, float]]:
    if window <= 1 or len(series) < 3:
        return series
    window = min(window, len(series))
    half = window // 2
    smoothed = []
    for i, (x, _) in enumerate(series):
        lo = max(0, i - half)
        hi = min(len(series), i + half + 1)
        y = sum(v for _, v in series[lo:hi]) / (hi - lo)
        smoothed.append((x, y))
    return smoothed


def chart_panel(x: float, y: float, w: float, h: float, title: str, key: str,
                base: list[dict], vc: list[dict]) -> str:
    s1 = points_for(base, key)
    s2 = points_for(vc, key)
    all_pts = s1 + s2
    if not all_pts:
        return ""
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    y_min = max(min(ys), 1e-5)
    y_max = max(ys)
    if y_max <= y_min:
        y_max = y_min * 10
    box = (x + 34, y + 36, w - 48, h - 66)
    out = [f'<g class="chart-panel movable">']
    out.append(rect(x, y, w, h, "#dbe4ee", "#fff", 6, 1))
    out.append(text(x + 14, y + 22, title, 13, NAVY, 760))
    bx, by, bw, bh = box
    for i in range(4):
        yy = by + bh * i / 3
        out.append(line(bx, yy, bx + bw, yy, GRID, 1))
    for i in range(4):
        xx = bx + bw * i / 3
        out.append(line(xx, by, xx, by + bh, GRID, 1))
    out.append(line(bx, by + bh, bx + bw, by + bh, "#cbd5e1", 1.2))
    out.append(line(bx, by, bx, by + bh, "#cbd5e1", 1.2))
    xspan = (min(xs), max(xs))
    yspan = (y_min, y_max)
    p1_raw = polyline_for(s1, box, xspan, yspan, True, False)
    p2_raw = polyline_for(s2, box, xspan, yspan, True, False)
    p1 = polyline_for(s1, box, xspan, yspan, True, True)
    p2 = polyline_for(s2, box, xspan, yspan, True, True)
    if p1_raw:
        out.append(f'<polyline points="{p1_raw}" fill="none" stroke="{GRAY}" stroke-width=".75" opacity=".26" stroke-linejoin="round" stroke-linecap="round"/>')
    if p2_raw:
        out.append(f'<polyline points="{p2_raw}" fill="none" stroke="{TEAL}" stroke-width=".75" opacity=".26" stroke-linejoin="round" stroke-linecap="round"/>')
    if p1:
        out.append(f'<polyline points="{p1}" fill="none" stroke="{GRAY}" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round"/>')
    if p2:
        out.append(f'<polyline points="{p2}" fill="none" stroke="{TEAL}" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>')
    out.append(text(bx + bw / 2, y + h - 12, "Training step", 10, "#475569", 500, "middle"))
    out.append(text(x + 13, by + bh / 2, "Loss", 10, "#475569", 500, "middle", extra=f'transform="rotate(-90 {x + 13:.1f} {by + bh / 2:.1f})"'))
    out.append("</g>")
    return "\n".join(out)


def evidence_curves(x: float, y: float, w: float, h: float) -> str:
    base = longest_run(read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_base_training_log.jsonl"))
    vc = longest_run(read_jsonl(ROOT / "meta_dreamer_pytorch" / "plots" / "df_traj_vc_training_log.jsonl"))
    out = [f'<g id="wandb-curves-vector" class="movable">']
    out.append(rect(x, y, w, h, "#dbe4ee", "#fff", 8, 1.4))
    out.append(text(x + w / 2, y + 31, "WandB Curves", 24, NAVY, 850, "middle"))
    out.append(line(x + w - 155, y + 28, x + w - 124, y + 28, GRAY, 3))
    out.append(text(x + w - 116, y + 33, "Base", 13, GRAY, 700))
    out.append(line(x + w - 155, y + 50, x + w - 124, y + 50, TEAL, 3))
    out.append(text(x + w - 116, y + 55, "Traj+Veh+Curv", 13, TEAL, 700))
    charts = [
        ("Trajectory consistency", "wm/loss_traj"),
        ("Continuous SIGReg", "wm/sigreg_deter+logits_loss"),
        ("Dynamics fit", "wm/loss_dyn"),
    ]
    cw = (w - 70) / 3
    for i, (title, key) in enumerate(charts):
        out.append(chart_panel(x + 22 + i * (cw + 12), y + 64, cw, h - 84, title, key, base, vc))
    out.append("</g>")
    return "\n".join(out)


def ablation_table(x: float, y: float, w: float, h: float) -> str:
    out = [f'<g id="ablation-table-vector" class="movable">']
    out.append(rect(x, y, w, h, NAVY, "#fff", 8, 1.4))
    out.append(text(x + w / 2, y + 32, "Ablation Table", 23, NAVY, 850, "middle"))
    headers = ["Model", "Success↑", "Collision↓", "Survival↑", "Reward↑"]
    col = [x + 20, x + 132, x + 226, x + 318, x + 410]
    out.append(line(x + 18, y + 55, x + w - 18, y + 55, "#cbd5e1", 1.2))
    for i, htxt in enumerate(headers):
        out.append(text(col[i], y + 82, htxt, 14, NAVY, 760))
    rows = [
        ["Ours", "1/1", "0/1", "1/1", "video"],
        ["PPO", "0%", "-", "↑", "survive"],
        ["KL WM", "unstable", "-", "-", "-"],
        ["DF-Base", "lower", "-", "-", "-"],
    ]
    for r, row in enumerate(rows):
        yy = y + 106 + r * 31
        out.append(f'<rect x="{x + 16:.1f}" y="{yy - 20:.1f}" width="{w - 32:.1f}" height="28" fill="{["#f1f5f9", "#fff"][r % 2]}"/>')
        for i, val in enumerate(row):
            color = TEAL if r == 0 and i in [1, 2, 3] else NAVY
            out.append(text(col[i], yy, val, 13, color, 760 if r == 0 else 500))
    out.append(text(x + 18, y + h - 31, "criterion: step ≥ merge_idx + 20", 12, "#475569", 500))
    out.append(text(x + 18, y + h - 13, "loc6/rec79/t97, merge_idx = 59", 12, "#475569", 500))
    out.append("</g>")
    return "\n".join(out)


def video_comparison(x: float, y: float, w: float, h: float) -> str:
    out = [f'<g id="gt-exph-video-vector" class="movable">']
    out.append(rect(x, y, w, h, NAVY, "#fff", 8, 1.4))
    out.append(text(x + w / 2, y + 32, "GT vs ExpH Video", 23, NAVY, 850, "middle"))
    out.append(text(x + 38, y + 88, "GT", 15, NAVY, 760))
    out.append(text(x + 28, y + 164, "ExpH", 15, NAVY, 760))
    for i, frame in enumerate(["gt_2s.png", "gt_6s.png", "gt_10s.png", "gt_14s.png"]):
        out.append(real_frame(frame, x + 82 + i * 86, y + 58, 70, 58))
    for i, frame in enumerate(["exph_2s.png", "exph_6s.png", "exph_10s.png", "exph_14s.png"]):
        out.append(real_frame(frame, x + 82 + i * 86, y + 132, 70, 58))
    out.append(text(x + w - 96, y + 101, "...", 24, NAVY, 850, "middle"))
    out.append(text(x + w - 96, y + 176, "...", 24, NAVY, 850, "middle"))
    out.append(arrow(x + 86, y + h - 28, x + w - 42, y + h - 28, INK, 3.2))
    out.append(text(x + 78, y + h - 8, "t", 16, NAVY, 500))
    out.append(text(x + w - 32, y + h - 8, "T", 16, NAVY, 500))
    out.append("</g>")
    return "\n".join(out)


def read_json(path_: Path) -> dict:
    if not path_.exists():
        return {}
    return json.loads(path_.read_text())


def moving_average(values: list[float], window: int = 30) -> list[float | None]:
    out: list[float | None] = []
    for i in range(len(values)):
        if i + 1 < window:
            out.append(None)
        else:
            seg = values[i + 1 - window:i + 1]
            out.append(sum(seg) / len(seg))
    return out


def scale_points(values: list[float | None], box: tuple[float, float, float, float],
                 yrange: tuple[float, float]) -> str:
    x0, y0, w, h = box
    ymin, ymax = yrange
    n = max(1, len(values) - 1)
    pts = []
    for i, val in enumerate(values):
        if val is None:
            continue
        px = x0 + i / n * w
        py = y0 + h - (float(val) - ymin) / max(1e-9, ymax - ymin) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def ppo_chart(x: float, y: float, w: float, h: float, title: str, values: list[float],
              ylabel: str, yrange: tuple[float, float], color: str = "#93c5fd") -> str:
    ma = moving_average(values, 30)
    box = (x + 50, y + 42, w - 68, h - 72)
    out = [f'<g class="movable ppo-chart">']
    out.append(rect(x, y, w, h, "#dbe4ee", "#fff", 6, 1))
    out.append(text(x + w / 2, y + 25, title, 18, NAVY, 800, "middle"))
    bx, by, bw, bh = box
    for i in range(4):
        yy = by + bh * i / 3
        out.append(line(bx, yy, bx + bw, yy, GRID, 1))
    for i in range(4):
        xx = bx + bw * i / 3
        out.append(line(xx, by, xx, by + bh, GRID, 1))
    out.append(line(bx, by + bh, bx + bw, by + bh, "#cbd5e1", 1.1))
    out.append(line(bx, by, bx, by + bh, "#cbd5e1", 1.1))
    raw = scale_points(values, box, yrange)
    sm = scale_points(ma, box, yrange)
    if raw:
        out.append(f'<polyline points="{raw}" fill="none" stroke="{color}" stroke-width="1.1" opacity=".45"/>')
    if sm:
        out.append(f'<polyline points="{sm}" fill="none" stroke="#dc2626" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>')
    out.append(text(bx + bw / 2, y + h - 12, "Episode", 11, "#475569", 500, "middle"))
    out.append(text(x + 15, by + bh / 2, ylabel, 11, "#475569", 500, "middle", extra=f'transform="rotate(-90 {x + 15:.1f} {by + bh / 2:.1f})"'))
    out.append("</g>")
    return "\n".join(out)


def ppo_failure_svg() -> str:
    data = read_json(ROOT / "ppo_training_logs_20251018_170448.json")
    rewards = [float(v) for v in data.get("episode_rewards", [])]
    lengths = [float(v) for v in data.get("episode_lengths", [])]
    value_losses = [float(v) for v in data.get("value_losses", [])]
    entropies = [float(v) for v in data.get("entropies", [])]
    success_rates = [float(v) for v in data.get("success_rates", [])]
    if rewards:
        rmin, rmax = min(rewards), max(rewards)
        rewards = [(v - rmin) / max(1e-9, rmax - rmin) * 100 for v in rewards]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="620" viewBox="0 0 1180 620" role="img" aria-label="PPO model-free baseline curves">',
        '<style>text{font-family:"Times New Roman","Microsoft YaHei",serif}</style>',
        '<rect width="1180" height="620" fill="#fff"/>',
        text(590, 46, "Model-Free PPO Baseline on Highway On-Ramp Merge", 30, NAVY, 900, "middle"),
        text(590, 78, "Reward and episode length improve, yet merge success remains 0% under the task success criterion.", 16, "#475569", 500, "middle"),
    ]
    out.append(ppo_chart(56, 108, 500, 210, "(a) Normalized Reward", rewards, "Reward", (0, 100)))
    out.append(ppo_chart(626, 108, 500, 210, "(b) Episode Length", lengths, "Steps", (0, 1000), "#5eead4"))
    ymax = max(value_losses) if value_losses else 1
    out.append(ppo_chart(56, 368, 500, 210, "(c) Value Loss", value_losses, "Loss", (0, ymax), "#93c5fd"))
    if entropies:
        out.append(ppo_chart(626, 368, 500, 210, "(d) Policy Entropy", entropies, "Entropy", (min(entropies) - .02, max(entropies) + .02), "#a78bfa"))
    out.append(rect(838, 78, 288, 38, "#fecaca", "#fff7f7", 6, 1.2))
    sr = max(success_rates) * 100 if success_rates else 0
    out.append(text(982, 103, f"Merge success: {sr:.1f}%", 17, "#b91c1c", 800, "middle"))
    out.append("</svg>")
    return "\n".join(out)


def make_svg() -> str:
    ensure_reference_crops()
    W, H = 1800, 960
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Editable academic technical roadmap">',
        '<defs>',
        '<filter id="softShadow" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="3" stdDeviation="3" flood-color="#0b1f45" flood-opacity=".10"/></filter>',
        '<style><![CDATA[',
        'svg{background:#fff} text{font-family:"Times New Roman","Microsoft YaHei",serif; dominant-baseline:auto} .movable{cursor:move} .module-card{filter:url(#softShadow)}',
        ']]></style>',
        '</defs>',
        '<rect width="1800" height="960" fill="#ffffff"/>',
        text(900, 58, "Decoder-Free World Model for Highway Merge", 50, NAVY, 900, "middle"),
    ]

    modules = [
        (24, 88, 380, 518, NAVY, "Data Construction", 1),
        (470, 88, 430, 518, TEAL, "Decoder-Free|World Model", 2),
        (970, 88, 430, 518, ORANGE, "Online Policy|Learning", 3),
        (1460, 88, 316, 518, NAVY, "Closed-Loop|Evaluation", 4),
    ]
    for m in modules:
        out.append(panel(*m))
    out.append(arrow(410, 205, 455, 205))
    out.append(arrow(910, 205, 955, 205))
    out.append(arrow(1410, 205, 1448, 205))

    out.append(crop_card("data-uav-tracks", "data_uav", 44, 170, 340, 116, NAVY))
    out.append(crop_card("data-lanelet-map", "data_lanelet", 44, 302, 340, 116, NAVY))
    out.append(crop_card("data-bev-episodes", "data_bev", 44, 434, 340, 142, NAVY))
    for i, name in enumerate(["wm_cnn", "wm_rssm", "wm_barlow", "wm_sigreg", "wm_heads"]):
        out.append(crop_card(f"wm-{name}", name, 490, 172 + i * 82, 390, 68, TEAL))
    for i, name in enumerate(["online_buffer", "online_prior", "online_reward"]):
        out.append(crop_card(f"online-{name}", name, 990, 172 + i * 98, 390, 78, ORANGE))
    out.append(crop_card("online-actor-critic", "online_actor", 990, 486, 390, 102, ORANGE))
    out.append(arrow(1066, 452, 1066, 486, INK, 3))
    out.append(arrow(1304, 452, 1304, 486, INK, 3))
    out.append(evaluation(1480, 172, 276))

    out.append(f'<g id="evidence-band" class="movable">')
    out.append(rect(22, 630, 1756, 292, NAVY, "#fff", 16, 2, 'stroke-dasharray="10 8"'))
    out.append(rect(38, 650, 116, 38, NAVY, NAVY, 6, 0))
    out.append(text(96, 675, "Evidence", 18, "#fff", 850, "middle"))
    out.append(evidence_curves(166, 650, 630, 248))
    out.append(ablation_table(820, 650, 376, 248))
    out.append(video_comparison(1220, 650, 530, 248))
    out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    svg = make_svg()
    ppo_svg = ppo_failure_svg()
    targets = [
        OUT / "technical_roadmap_academic_editable.svg",
        DOC_OUT / "technical_roadmap_academic_editable.svg",
    ]
    for target in targets:
        target.write_text(svg)
        print(target)
    for target in [
        OUT / "ppo_model_free_failure.svg",
        DOC_OUT / "ppo_model_free_failure.svg",
    ]:
        target.write_text(ppo_svg)
        print(target)
    editor = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Editable Technical Roadmap</title>
  <style>
    body {{ margin: 0; background: #eef3f8; font-family: "Times New Roman", "Microsoft YaHei", serif; }}
    .toolbar {{ position: sticky; top: 0; z-index: 2; display: flex; gap: 10px; align-items: center; padding: 10px 14px; background: #0b1f45; color: #fff; }}
    button {{ border: 1px solid rgba(255,255,255,.35); background: #fff; color: #0b1f45; border-radius: 6px; padding: 6px 10px; font-weight: 700; cursor: pointer; }}
    .hint {{ opacity: .78; font-size: 13px; }}
    .canvas {{ width: min(100vw, 1800px); margin: 0 auto; background: #fff; box-shadow: 0 10px 30px rgba(15,23,42,.12); }}
    svg {{ width: 100%; height: auto; display: block; }}
    .selected > rect:first-child, .selected.module > rect:first-child {{ stroke-width: 4 !important; }}
  </style>
</head>
<body>
  <div class="toolbar">
    <button id="download">Download SVG</button>
    <button id="reset">Reset View</button>
    <span class="hint">拖动任意模块/图标/证据面板；导出后仍是纯 SVG。</span>
  </div>
  <div class="canvas">{svg}</div>
  <script>
    const svg = document.querySelector('svg');
    const original = svg.outerHTML;
    let active = null;
    let start = null;
    let current = null;

    function point(evt) {{
      const p = svg.createSVGPoint();
      p.x = evt.clientX;
      p.y = evt.clientY;
      return p.matrixTransform(svg.getScreenCTM().inverse());
    }}

    function translateOf(el) {{
      const match = /translate\\(([-0-9.]+)[ ,]([-0-9.]+)\\)/.exec(el.getAttribute('transform') || '');
      return match ? [parseFloat(match[1]), parseFloat(match[2])] : [0, 0];
    }}

    svg.querySelectorAll('.movable').forEach(el => {{
      el.addEventListener('pointerdown', evt => {{
        evt.stopPropagation();
        active?.classList.remove('selected');
        active = el;
        active.classList.add('selected');
        start = point(evt);
        current = translateOf(active);
        active.setPointerCapture(evt.pointerId);
      }});
    }});

    svg.addEventListener('pointermove', evt => {{
      if (!active || !start) return;
      const p = point(evt);
      const dx = p.x - start.x;
      const dy = p.y - start.y;
      active.setAttribute('transform', `translate(${{(current[0] + dx).toFixed(1)}} ${{(current[1] + dy).toFixed(1)}})`);
    }});

    svg.addEventListener('pointerup', () => {{
      active = null;
      start = null;
      current = null;
    }});

    document.getElementById('download').onclick = () => {{
      const blob = new Blob([svg.outerHTML], {{ type: 'image/svg+xml' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'technical_roadmap_academic_editable.svg';
      a.click();
      URL.revokeObjectURL(a.href);
    }};

    document.getElementById('reset').onclick = () => {{
      document.querySelector('.canvas').innerHTML = original;
      location.reload();
    }};
  </script>
</body>
</html>
"""
    for target in [
        OUT / "technical_roadmap_academic_editable_editor.html",
        DOC_OUT / "technical_roadmap_academic_editable_editor.html",
    ]:
        target.write_text(editor)
        print(target)
    print("contains <image>:", "<image" in svg)


if __name__ == "__main__":
    main()
