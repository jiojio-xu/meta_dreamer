#!/usr/bin/env python3
"""将包含连续 BEV 图片的主 NPZ 转换为视频和轻量元数据 NPZ。

输出目录保留输入目录层级。每个 ``trackN.npz`` 会生成：

* ``trackN.mp4``：中心裁剪后的连续 BEV，默认 300x300、25 fps、H.264 4:4:4；
* ``trackN.npz``：原有非图片字段以及视频格式元数据；
* ``trackN_surrounding.npz``：若源文件存在则原样复制，保持历史实验兼容。

转换默认不修改或删除源数据。已有且通过快速校验的输出会被跳过，因此可安全断点续跑。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


REQUIRED_FIELDS = ("bev_images", "actions", "rewards", "dones")
DEFAULT_DROP_FIELDS = (
    "road_mask",
    "ramp_mask",
    "vehicle_heatmap",
    "ramp_phase",
)
FORMAT_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将 exiD BEV NPZ 转为视频支持的数据格式")
    parser.add_argument("--input-dir", required=True, help="旧 NPZ 数据根目录")
    parser.add_argument("--output-dir", required=True, help="新视频数据根目录")
    parser.add_argument("--size", type=int, default=300, help="输出方形分辨率，默认 300")
    parser.add_argument("--fps", type=float, default=25.0, help="视频帧率，默认 25")
    parser.add_argument(
        "--codec",
        choices=("h264", "hevc"),
        default="h264",
        help="视频编码；默认 H.264 以保留 4:4:4 色彩并提高随机解码速度",
    )
    parser.add_argument("--crf", type=int, default=10, help="编码 CRF，越低质量越高")
    parser.add_argument("--preset", default="fast", help="编码预设")
    parser.add_argument(
        "--pixel-format",
        choices=("yuv420p", "yuv444p"),
        default="yuv444p",
        help="色度格式；BEV 默认使用 4:4:4 保留彩色边界",
    )
    parser.add_argument("--gop", type=int, default=25, help="关键帧间隔，默认 25 帧")
    parser.add_argument("--threads", type=int, default=2, help="单个编码进程线程数")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg 可执行文件")
    parser.add_argument("--limit", type=int, default=0, help="最多转换多少条，0 表示不限制")
    parser.add_argument(
        "--sample-per-location",
        type=int,
        default=0,
        help="每个 loc 均匀抽取若干条用于试转，0 表示关闭",
    )
    parser.add_argument("--num-shards", type=int, default=1, help="总分片数")
    parser.add_argument("--shard-index", type=int, default=0, help="当前分片编号，从 0 开始")
    parser.add_argument("--verify-samples", type=int, default=8, help="每条视频抽查帧数")
    parser.add_argument("--min-psnr", type=float, default=30.0, help="最低平均 PSNR")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有有效输出")
    parser.add_argument(
        "--no-copy-surrounding",
        action="store_true",
        help="不复制轻量 surrounding sidecar",
    )
    parser.add_argument(
        "--drop-fields",
        nargs="*",
        default=list(DEFAULT_DROP_FIELDS),
        help="不写入新元数据 NPZ 的旧字段",
    )
    return parser.parse_args()


def find_main_npz(data_dir: Path) -> list[Path]:
    return [
        path
        for path in sorted(data_dir.glob("**/track*.npz"))
        if not path.name.endswith("_surrounding.npz")
    ]


def location_key(path: Path, root: Path) -> str:
    for part in path.relative_to(root).parts[:-1]:
        if part.startswith("loc") and part[3:].isdigit():
            return part
    return "unknown"


def stratified_sample(files: list[Path], root: Path, count: int) -> list[Path]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        groups[location_key(path, root)].append(path)

    selected: list[Path] = []
    for key in sorted(groups):
        group = groups[key]
        if len(group) <= count:
            selected.extend(group)
            continue
        indices = np.linspace(0, len(group) - 1, count, dtype=np.int64)
        selected.extend(group[int(index)] for index in indices)
    return sorted(selected)


def select_files(files: list[Path], root: Path, args: argparse.Namespace) -> list[Path]:
    selected = files
    if args.sample_per_location > 0:
        selected = stratified_sample(selected, root, args.sample_per_location)
    if args.limit > 0:
        selected = selected[: args.limit]
    return [
        path
        for index, path in enumerate(selected)
        if index % args.num_shards == args.shard_index
    ]


def require_tools(args: argparse.Namespace) -> None:
    if args.size <= 0 or args.fps <= 0 or args.gop <= 0 or args.threads <= 0:
        raise SystemExit("size、fps、gop 和 threads 必须为正数")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("分片参数无效")
    try:
        result = subprocess.run(
            [args.ffmpeg, "-hide_banner", "-encoders"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"无法运行 ffmpeg：{exc}") from exc
    encoder = "libx264" if args.codec == "h264" else "libx265"
    if encoder not in result.stdout:
        raise SystemExit(f"当前 ffmpeg 未包含 {encoder} 编码器")


def scalar(data: np.lib.npyio.NpzFile, key: str, default: object = None) -> object:
    if key not in data:
        return default
    value = data[key]
    return value.item() if value.ndim == 0 else value


def output_is_valid(
    metadata_path: Path,
    video_path: Path,
    args: argparse.Namespace,
) -> bool:
    if not metadata_path.is_file() or not video_path.is_file() or video_path.stat().st_size == 0:
        return False
    try:
        with np.load(metadata_path, allow_pickle=False) as data:
            expected = int(scalar(data, "video_frame_count", -1))
            if expected <= 0 or data["actions"].shape[0] != expected:
                return False
            expected_storage = f"{args.codec}_video"
            if scalar(data, "bev_storage", "") != expected_storage:
                return False
            if int(scalar(data, "video_width", -1)) != args.size:
                return False
            if int(scalar(data, "video_height", -1)) != args.size:
                return False
            if int(scalar(data, "video_crf", -1)) != args.crf:
                return False
            if int(scalar(data, "video_gop", -1)) != args.gop:
                return False
            if scalar(data, "video_pixel_format", "") != args.pixel_format:
                return False
            if not math.isclose(float(scalar(data, "video_fps", -1)), args.fps):
                return False
        capture = cv2.VideoCapture(str(video_path))
        actual = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT))) if capture.isOpened() else -1
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))) if capture.isOpened() else -1
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) if capture.isOpened() else -1
        capture.release()
        return actual == expected and (width, height) == (args.size, args.size)
    except (OSError, ValueError, KeyError):
        return False


def ffmpeg_command(
    args: argparse.Namespace,
    width: int,
    height: int,
    output_path: Path,
) -> list[str]:
    crop_size = min(width, height)
    crop_x = (width - crop_size) // 2
    crop_y = (height - crop_size) // 2
    filters = [f"crop={crop_size}:{crop_size}:{crop_x}:{crop_y}"]
    if crop_size != args.size:
        filters.append(f"scale={args.size}:{args.size}:flags=lanczos")
    command = [
        args.ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(args.fps),
        "-i",
        "pipe:0",
        "-vf",
        ",".join(filters),
        "-an",
    ]
    if args.codec == "h264":
        command.extend([
            "-c:v", "libx264",
            "-preset", args.preset,
            "-crf", str(args.crf),
            "-g", str(args.gop),
            "-keyint_min", str(args.gop),
            "-sc_threshold", "0",
            "-tag:v", "avc1",
        ])
    else:
        x265_params = (
            f"keyint={args.gop}:min-keyint={args.gop}:scenecut=0:range=full:"
            f"pools={args.threads}:frame-threads={min(args.threads, 4)}"
        )
        command.extend([
            "-c:v", "libx265",
            "-preset", args.preset,
            "-crf", str(args.crf),
            "-x265-params", x265_params,
            "-tag:v", "hvc1",
        ])
    command.extend([
        "-pix_fmt",
        args.pixel_format,
        "-color_range",
        "pc",
        "-movflags",
        "+faststart",
        "-threads",
        str(args.threads),
        "-f",
        "mp4",
        str(output_path),
    ])
    return command


def encode_video(
    images: np.ndarray,
    output_path: Path,
    args: argparse.Namespace,
) -> None:
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError(f"bev_images 格式错误：shape={images.shape}, dtype={images.dtype}")
    _, height, width, _ = images.shape
    process = subprocess.Popen(
        ffmpeg_command(args, width, height, output_path),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for start in range(0, len(images), 32):
            chunk = np.ascontiguousarray(images[start : start + 32])
            process.stdin.write(chunk.tobytes())
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(f"ffmpeg 编码失败（{return_code}）：{stderr.strip()}")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("ffmpeg 未生成有效视频")


def reference_frame(frame: np.ndarray, size: int) -> np.ndarray:
    height, width = frame.shape[:2]
    crop_size = min(height, width)
    y = (height - crop_size) // 2
    x = (width - crop_size) // 2
    cropped = frame[y : y + crop_size, x : x + crop_size]
    if crop_size != size:
        cropped = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    return cropped


def verify_video(
    video_path: Path,
    images: np.ndarray,
    size: int,
    sample_count: int,
    min_psnr: float,
) -> tuple[float, float]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV 无法打开输出视频")
    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if frame_count != len(images):
        capture.release()
        raise RuntimeError(f"帧数不一致：视频 {frame_count}，源数据 {len(images)}")
    if (width, height) != (size, size):
        capture.release()
        raise RuntimeError(f"分辨率不一致：视频 {width}x{height}，期望 {size}x{size}")

    indices = np.unique(np.linspace(0, len(images) - 1, min(sample_count, len(images)), dtype=int))
    squared_error = 0.0
    absolute_error = 0.0
    value_count = 0
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, decoded_bgr = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"无法读取视频第 {index} 帧")
        decoded = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
        reference = reference_frame(images[int(index)], size)
        difference = decoded.astype(np.float32) - reference.astype(np.float32)
        squared_error += float(np.square(difference).sum())
        absolute_error += float(np.abs(difference).sum())
        value_count += difference.size
    capture.release()

    mse = squared_error / max(value_count, 1)
    mae = absolute_error / max(value_count, 1)
    psnr = math.inf if mse == 0 else 10.0 * math.log10((255.0**2) / mse)
    if psnr < min_psnr:
        raise RuntimeError(f"视频质量未达标：PSNR={psnr:.2f} dB < {min_psnr:.2f} dB")
    return psnr, mae


def write_npz_atomic(path: Path, payload: dict[str, np.ndarray]) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("wb") as file:
            np.savez_compressed(file, **payload)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def copy_atomic(source: Path, destination: Path) -> None:
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        shutil.copy2(source, temp_path)
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)


def convert_one(
    source: Path,
    input_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    relative = source.relative_to(input_dir)
    metadata_path = output_dir / relative
    video_path = metadata_path.with_suffix(".mp4")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    surrounding_source = source.with_name(f"{source.stem}_surrounding.npz")
    surrounding_output = metadata_path.with_name(f"{metadata_path.stem}_surrounding.npz")

    if not args.overwrite and output_is_valid(metadata_path, video_path, args):
        if (
            surrounding_source.is_file()
            and not args.no_copy_surrounding
            and not surrounding_output.is_file()
        ):
            copy_atomic(surrounding_source, surrounding_output)
        output_bytes = metadata_path.stat().st_size + video_path.stat().st_size
        if surrounding_output.is_file():
            output_bytes += surrounding_output.stat().st_size
        return {
            "status": "skipped",
            "source": str(relative),
            "source_bytes": source.stat().st_size,
            "output_bytes": output_bytes,
        }

    with np.load(source, allow_pickle=False) as data:
        missing = [field for field in REQUIRED_FIELDS if field not in data]
        if missing:
            raise ValueError(f"缺少必要字段：{missing}")
        images = data["bev_images"]
        frame_count = len(images)
        for field in ("actions", "rewards", "dones"):
            if len(data[field]) != frame_count:
                raise ValueError(
                    f"字段长度不一致：bev_images={frame_count}, {field}={len(data[field])}"
                )

        temp_video = video_path.with_name(f".{video_path.stem}.{os.getpid()}.tmp.mp4")
        try:
            encode_video(images, temp_video, args)
            psnr, mae = verify_video(
                temp_video,
                images,
                args.size,
                args.verify_samples,
                args.min_psnr,
            )
            payload = {
                key: data[key]
                for key in data.files
                if key != "bev_images" and key not in set(args.drop_fields)
            }
            payload.update(
                {
                    "bev_storage": np.asarray(f"{args.codec}_video"),
                    "bev_format_version": np.asarray(FORMAT_VERSION, dtype=np.int16),
                    "video_file": np.asarray(video_path.name),
                    "video_codec": np.asarray(args.codec),
                    "video_frame_count": np.asarray(frame_count, dtype=np.int32),
                    "video_fps": np.asarray(args.fps, dtype=np.float32),
                    "video_height": np.asarray(args.size, dtype=np.int16),
                    "video_width": np.asarray(args.size, dtype=np.int16),
                    "video_crf": np.asarray(args.crf, dtype=np.int16),
                    "video_gop": np.asarray(args.gop, dtype=np.int16),
                    "video_pixel_format": np.asarray(args.pixel_format),
                    "video_color_range": np.asarray("full"),
                    "video_verify_psnr_db": np.asarray(psnr, dtype=np.float32),
                    "video_verify_mae": np.asarray(mae, dtype=np.float32),
                }
            )
            os.replace(temp_video, video_path)
            write_npz_atomic(metadata_path, payload)
        finally:
            temp_video.unlink(missing_ok=True)

    if surrounding_source.is_file() and not args.no_copy_surrounding:
        if args.overwrite or not surrounding_output.is_file():
            copy_atomic(surrounding_source, surrounding_output)

    output_bytes = metadata_path.stat().st_size + video_path.stat().st_size
    if surrounding_output.is_file():
        output_bytes += surrounding_output.stat().st_size
    return {
        "status": "converted",
        "source": str(relative),
        "source_bytes": source.stat().st_size,
        "output_bytes": output_bytes,
        "frames": frame_count,
        "psnr_db": round(psnr, 3),
        "mae": round(mae, 3),
    }


def append_manifest(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def format_gib(byte_count: int) -> str:
    return f"{byte_count / 1024**3:.2f} GiB"


def main() -> None:
    args = parse_args()
    require_tools(args)
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"输入目录不存在：{input_dir}")
    if input_dir == output_dir:
        raise SystemExit("输入与输出目录不能相同")

    all_files = find_main_npz(input_dir)
    if not all_files:
        raise SystemExit(f"没有找到主 NPZ：{input_dir}")
    files = select_files(all_files, input_dir, args)
    source_total = sum(path.stat().st_size for path in all_files)
    manifest = output_dir / "manifests" / f"conversion_shard_{args.shard_index:03d}.jsonl"

    print(f"源数据：{input_dir}")
    print(f"输出：{output_dir}")
    print(f"主 NPZ：总计 {len(all_files)}，当前分片 {len(files)}")
    print(
        f"参数：{args.size}x{args.size}, {args.codec.upper()} CRF {args.crf}, "
        f"{args.pixel_format}, GOP {args.gop}"
    )

    converted = skipped = failed = 0
    converted_source_bytes = converted_output_bytes = 0
    start_time = time.time()
    for index, source in enumerate(files, start=1):
        record: dict[str, object]
        try:
            record = convert_one(source, input_dir, output_dir, args)
            if record["status"] == "skipped":
                skipped += 1
            else:
                converted += 1
            converted_source_bytes += int(record["source_bytes"])
            converted_output_bytes += int(record["output_bytes"])
            detail = "跳过" if record["status"] == "skipped" else f"PSNR {record['psnr_db']} dB"
            print(f"[{index}/{len(files)}] {record['source']}：{detail}", flush=True)
        except Exception as exc:
            failed += 1
            record = {
                "status": "failed",
                "source": str(source.relative_to(input_dir)),
                "error": str(exc),
            }
            print(f"[{index}/{len(files)}] 失败 {record['source']}：{exc}", file=sys.stderr, flush=True)
        record["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        record["shard_index"] = args.shard_index
        append_manifest(manifest, record)

    elapsed = time.time() - start_time
    print("\n转换汇总")
    print(f"  成功：{converted}，跳过：{skipped}，失败：{failed}")
    print(f"  当前源体积：{format_gib(converted_source_bytes)}")
    print(f"  当前输出体积：{format_gib(converted_output_bytes)}")
    if converted_source_bytes:
        ratio = converted_output_bytes / converted_source_bytes
        projected = int(source_total * ratio)
        print(f"  压缩比例：{ratio:.4f}")
        print(f"  按当前样本估算全量：{format_gib(projected)}")
    print(f"  用时：{elapsed:.1f} 秒")
    print(f"  清单：{manifest}")
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
