"""快速审计轨迹 NPZ，并生成固定数据清单。"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = 2
REQUIRED_FIELDS = ("actions", "rewards", "dones")
SPLITS = {0: "train", 1: "val", 2: "train", 3: "test", 4: "train", 5: "train", 6: "train"}
TRACK_PATTERN = re.compile(r"^track(\d+)$")


def _npy_header(stream: Any) -> tuple[tuple[int, ...], np.dtype]:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    else:
        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    return tuple(shape), np.dtype(dtype)


def read_npz_headers(path: Path) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    """只读 NPY 头，不解压大型图像数组。"""
    headers: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".npy"):
                continue
            with archive.open(name) as stream:
                headers[name[:-4]] = _npy_header(stream)
    return headers


def _scalar(data: np.lib.npyio.NpzFile, key: str, default: Any = None) -> Any:
    if key not in data:
        return default
    value = data[key]
    return value.item() if value.ndim == 0 else value


def _location_from_path(path: Path) -> int | None:
    for part in path.parts:
        if part.startswith("loc") and part[3:].isdigit():
            return int(part[3:])
    return None


def find_tracks(root: Path) -> list[Path]:
    return [
        path
        for path in sorted(root.rglob("track*.npz"))
        if TRACK_PATTERN.fullmatch(path.stem)
    ]


def inspect_track(path: Path, root: Path) -> dict[str, Any]:
    errors: list[str] = []
    record: dict[str, Any] = {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "status": "valid",
    }
    try:
        headers = read_npz_headers(path)
        missing = [key for key in REQUIRED_FIELDS if key not in headers]
        if missing:
            errors.append(f"缺少字段: {','.join(missing)}")

        actions_shape = headers.get("actions", ((), np.dtype("f4")))[0]
        frame_count = int(actions_shape[0]) if actions_shape else 0
        if len(actions_shape) != 2 or actions_shape[-1] != 2:
            errors.append(f"actions 形状错误: {actions_shape}")
        for key in ("rewards", "dones"):
            shape = headers.get(key, ((), np.dtype("f4")))[0]
            if not shape or shape[0] != frame_count:
                errors.append(f"{key} 长度与 actions 不一致: {shape}")

        has_images = "bev_images" in headers
        with np.load(path, allow_pickle=False) as data:
            path_location = _location_from_path(path)
            location_id = int(_scalar(data, "location_id", -1 if path_location is None else path_location))
            recording_id = int(_scalar(data, "recording_id", -1))
            track_id = int(_scalar(data, "track_id", TRACK_PATTERN.fullmatch(path.stem).group(1)))
            storage = str(_scalar(data, "bev_storage", "npz" if has_images else ""))
            if "actions" in data and not np.isfinite(data["actions"]).all():
                errors.append("actions 含 NaN 或 Inf")
            if "rewards" in data and not np.isfinite(data["rewards"]).all():
                errors.append("rewards 含 NaN 或 Inf")
            if not has_images:
                video_file = _scalar(data, "video_file", path.with_suffix(".mp4").name)
                if isinstance(video_file, bytes):
                    video_file = video_file.decode("utf-8")
                video_path = Path(str(video_file))
                if not video_path.is_absolute():
                    video_path = path.parent / video_path
                if storage not in {"h264_video", "hevc_video"} or not video_path.is_file():
                    errors.append("缺少 bev_images 或有效视频")

        if location_id not in SPLITS:
            errors.append(f"location_id 无效: {location_id}")
        record.update({
            "location_id": location_id,
            "recording_id": recording_id,
            "track_id": track_id,
            "frames": frame_count,
            "split": SPLITS.get(location_id, "invalid"),
            "bev_storage": storage,
            "fields": sorted(headers),
        })
    except Exception as exc:
        errors.append(f"无法读取: {type(exc).__name__}: {exc}")

    if errors:
        record["status"] = "invalid"
        record["errors"] = errors
    return record


def build_manifest(data_dir: Path) -> dict[str, Any]:
    tracks = [inspect_track(path, data_dir) for path in find_tracks(data_dir)]
    valid = [item for item in tracks if item["status"] == "valid"]
    split_counts = Counter(item["split"] for item in valid)
    location_counts = Counter(str(item["location_id"]) for item in valid)
    return {
        "schema_version": SCHEMA_VERSION,
        "data_root": str(data_dir.resolve()),
        "summary": {
            "total": len(tracks),
            "valid": len(valid),
            "invalid": len(tracks) - len(valid),
            "frames": sum(item["frames"] for item in valid),
            "bytes": sum(item["bytes"] for item in tracks),
            "splits": dict(sorted(split_counts.items())),
            "locations": dict(sorted(location_counts.items(), key=lambda item: int(item[0]))),
        },
        "tracks": tracks,
    }


def write_json_atomic(value: Any, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=output.name, dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> None:
    parser = argparse.ArgumentParser(description="审计轨迹并生成 dataset_manifest_v2.json")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = build_manifest(args.data_dir)
    write_json_atomic(manifest, args.output)
    summary = manifest["summary"]
    print(f"完成: valid={summary['valid']} invalid={summary['invalid']} output={args.output}")


if __name__ == "__main__":
    main()
