"""Compose bilingual overview sheets from real MetaDrive BEV screenshots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


TEXT = {
    "zh": {
        "title": "exiD 七处汇入场景：真实 MetaDrive 俯瞰回放",
        "subtitle": "每行一处 location；蓝色车辆为基于原始 exiD 轨迹回放的 ego；相机高度 100 m",
        "stages": ["真实起点", "进入固定汇入走廊", "稳定进入主路"],
        "row": "loc{loc} · rec{rec:02d} · track{track} · 起始 lane {lane}",
    },
    "en": {
        "title": "exiD seven merge locations: real MetaDrive BEV replay",
        "subtitle": "One location per row; blue ego replays the raw exiD trajectory; camera height 100 m",
        "stages": ["raw start", "fixed-corridor entry", "stable mainline entry"],
        "row": "loc{loc} · rec{rec:02d} · track{track} · start lane {lane}",
    },
}


def font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def find_image(root: Path, manifest: dict, stage: str) -> Path:
    name = manifest["files"][stage]
    path = root / name
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def compose(root: Path, language: str, output: Path) -> None:
    labels = TEXT[language]
    manifests = [json.loads((root / f"loc{loc}_render_manifest.json").read_text(encoding="utf-8")) for loc in range(7)]
    thumb = 360; left = 300; top = 175; row_h = 390; width = left + 3 * thumb + 64; height = top + 7 * row_h + 40
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_f, subtitle_f, stage_f, row_f = font(34), font(18), font(18), font(16)
    draw.text((24, 20), labels["title"], fill="#162235", font=title_f)
    draw.text((24, 72), labels["subtitle"], fill="#4b5563", font=subtitle_f)
    for j, stage in enumerate(labels["stages"]):
        x = left + j * thumb + 6
        draw.text((x, 118), stage, fill="#1f2937", font=stage_f)
    for i, item in enumerate(manifests):
        y = top + i * row_h
        draw.rectangle((0, y - 3, width, y + row_h - 7), outline="#d1d5db", width=1)
        row_text = labels["row"].format(loc=item["location_id"], rec=item["recording_id"], track=item["track_id"], lane=item["start_lane_id"])
        draw.multiline_text((18, y + 95), row_text, fill="#1f2937", font=row_f, spacing=4)
        for j, stage in enumerate(["start", "corridor_entry", "mainline_stable"]):
            image = Image.open(find_image(root, item, stage)).convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
            canvas.paste(image, (left + j * thumb, y + 4))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=95)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    for lang in ("zh", "en"):
        compose(args.input_dir, lang, args.output_dir / f"final_exid_metadrive_bev_overview_{lang}.png")


if __name__ == "__main__":
    main()
