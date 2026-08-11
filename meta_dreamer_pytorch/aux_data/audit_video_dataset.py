#!/usr/bin/env python3
"""验收视频版 exiD 数据集的完整性、质量和容量。"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="验收视频版 exiD 数据集")
    parser.add_argument("--data-dir", required=True, help="视频数据集根目录")
    parser.add_argument("--expected-tracks", type=int, default=8369, help="期望主轨迹数")
    parser.add_argument("--max-size-gib", type=float, default=60.0, help="容量上限")
    parser.add_argument("--min-psnr", type=float, default=40.0, help="最低转换 PSNR")
    parser.add_argument(
        "--decode-samples", type=int, default=100, help="均匀抽查可解码的视频数"
    )
    parser.add_argument("--max-errors", type=int, default=50, help="最多打印多少条错误")
    return parser.parse_args()


def main_npz(data_dir: Path) -> list[Path]:
    return [
        path
        for path in sorted(data_dir.glob("**/track*.npz"))
        if not path.name.endswith("_surrounding.npz")
    ]


def scalar(data: np.lib.npyio.NpzFile, key: str, default: object = None) -> object:
    if key not in data:
        return default
    value = data[key]
    return value.item() if value.ndim == 0 else value


def decode_check(video_path: Path, expected_frames: int, expected_size: int) -> str | None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return "OpenCV 无法打开视频"

    actual_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if actual_frames != expected_frames:
        capture.release()
        return f"视频帧数 {actual_frames} != 元数据 {expected_frames}"
    if (width, height) != (expected_size, expected_size):
        capture.release()
        return f"视频分辨率 {width}x{height} != {expected_size}x{expected_size}"

    for frame_index in (0, expected_frames // 2, expected_frames - 1):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            return f"第 {frame_index} 帧无法解码"
    capture.release()
    return None


def add_error(errors: list[str], message: str, max_errors: int) -> None:
    if len(errors) < max_errors:
        errors.append(message)


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"数据目录不存在：{data_dir}")

    metadata_files = main_npz(data_dir)
    video_files = sorted(data_dir.glob("**/track*.mp4"))
    total_bytes = sum(path.stat().st_size for path in data_dir.rglob("*") if path.is_file())
    max_bytes = int(args.max_size_gib * 1024**3)
    errors: list[str] = []
    psnr_values: list[float] = []
    frame_counts: dict[Path, tuple[int, int]] = {}

    if len(metadata_files) != args.expected_tracks:
        add_error(
            errors,
            f"主 NPZ 数量 {len(metadata_files)} != 期望 {args.expected_tracks}",
            args.max_errors,
        )
    if len(video_files) != args.expected_tracks:
        add_error(
            errors,
            f"MP4 数量 {len(video_files)} != 期望 {args.expected_tracks}",
            args.max_errors,
        )
    if total_bytes > max_bytes:
        add_error(
            errors,
            f"总容量 {total_bytes / 1024**3:.2f} GiB > 上限 {args.max_size_gib:.2f} GiB",
            args.max_errors,
        )

    for metadata_path in metadata_files:
        try:
            with np.load(metadata_path, allow_pickle=False) as data:
                storage = scalar(data, "bev_storage", "")
                if storage not in ("h264_video", "hevc_video"):
                    raise ValueError(f"未知 bev_storage：{storage}")
                expected_frames = int(scalar(data, "video_frame_count", -1))
                action_frames = len(data["actions"])
                if expected_frames <= 0 or expected_frames != action_frames:
                    raise ValueError(
                        f"帧数不一致：video={expected_frames}, actions={action_frames}"
                    )
                video_name = str(scalar(data, "video_file", metadata_path.stem + ".mp4"))
                video_path = metadata_path.parent / video_name
                if not video_path.is_file() or video_path.stat().st_size == 0:
                    raise ValueError(f"视频缺失：{video_path.name}")
                psnr = float(scalar(data, "video_verify_psnr_db", math.nan))
                if not math.isfinite(psnr) or psnr < args.min_psnr:
                    raise ValueError(f"PSNR {psnr:.2f} dB < {args.min_psnr:.2f} dB")
                size = int(scalar(data, "video_width", -1))
                if size <= 0 or int(scalar(data, "video_height", -1)) != size:
                    raise ValueError("视频尺寸元数据无效")
                psnr_values.append(psnr)
                frame_counts[metadata_path] = (expected_frames, size)
        except Exception as exc:
            add_error(errors, f"{metadata_path.relative_to(data_dir)}：{exc}", args.max_errors)

    valid_metadata = sorted(frame_counts)
    if valid_metadata and args.decode_samples > 0:
        sample_count = min(args.decode_samples, len(valid_metadata))
        indices = np.unique(np.linspace(0, len(valid_metadata) - 1, sample_count, dtype=int))
        for index in indices:
            metadata_path = valid_metadata[int(index)]
            expected_frames, size = frame_counts[metadata_path]
            with np.load(metadata_path, allow_pickle=False) as data:
                video_name = str(scalar(data, "video_file", metadata_path.stem + ".mp4"))
            problem = decode_check(metadata_path.parent / video_name, expected_frames, size)
            if problem:
                add_error(
                    errors,
                    f"{metadata_path.relative_to(data_dir)}：{problem}",
                    args.max_errors,
                )

    print("视频数据集验收")
    print(f"  主 NPZ：{len(metadata_files)}")
    print(f"  MP4：{len(video_files)}")
    print(f"  总容量：{total_bytes / 1024**3:.2f} GiB")
    if psnr_values:
        print(
            f"  PSNR：最低 {min(psnr_values):.2f} dB，"
            f"平均 {float(np.mean(psnr_values)):.2f} dB"
        )
    print(f"  解码抽查：{min(args.decode_samples, len(valid_metadata))}")
    print(f"  错误：{len(errors)}")
    for error in errors:
        print(f"    - {error}")
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
