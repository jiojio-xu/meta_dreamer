#!/usr/bin/env python3
"""审计并原子化删除旧 NPZ 中不再使用的派生字段。

默认只删除训练代码没有消费者的四个旧辅助标签：

    road_mask, ramp_mask, vehicle_heatmap, ramp_phase

脚本默认仅审计；显式传入 ``--apply`` 才会修改文件。修改时先复制到同目录
临时文件，调用 zip 删除目标成员，验证核心字段和归档完整性后再原子替换原文件。

示例：

    python3 aux_data/prune_npz_fields.py \
        --data-dir /path/to/exid_dreamer_data

    python3 aux_data/prune_npz_fields.py \
        --data-dir /path/to/exid_dreamer_data --apply
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path


DEFAULT_DROP_FIELDS = (
    "road_mask",
    "ramp_mask",
    "vehicle_heatmap",
    "ramp_phase",
)

# 这些字段用于确认清理没有破坏当前 legacy OfflineDataset。
REQUIRED_LEGACY_FIELDS = {
    "bev_images.npy",
    "actions.npy",
    "rewards.npy",
    "dones.npy",
    "positions.npy",
    "recording_id.npy",
    "track_id.npy",
    "location_id.npy",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="审计或删除 NPZ 中不再使用的旧辅助字段")
    parser.add_argument("--data-dir", required=True, help="exid_dreamer_data 根目录")
    parser.add_argument(
        "--fields",
        nargs="+",
        default=list(DEFAULT_DROP_FIELDS),
        help="要删除的字段名；默认删除旧 mask/heatmap/phase 标签",
    )
    parser.add_argument("--apply", action="store_true", help="实际修改；默认仅审计")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少个主 NPZ，0 表示全部")
    return parser.parse_args()


def find_npz_files(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.glob("**/track*.npz"))
    return [path for path in files if not path.name.endswith("_surrounding.npz")]


def inspect_archive(path: Path, target_members: set[str]) -> tuple[list[str], int, int]:
    with zipfile.ZipFile(path, "r") as archive:
        infos = {info.filename: info for info in archive.infolist()}
        present = sorted(target_members.intersection(infos))
        raw_bytes = sum(infos[name].file_size for name in present)
        compressed_bytes = sum(infos[name].compress_size for name in present)
    return present, raw_bytes, compressed_bytes


def prune_archive(path: Path, members: list[str]) -> None:
    temp_fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.prune-", suffix=".npz", dir=path.parent
    )
    os.close(temp_fd)
    temp_path = Path(temp_name)

    try:
        shutil.copy2(path, temp_path)
        result = subprocess.run(
            ["zip", "-q", "-d", str(temp_path), *members],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or f"zip 退出码 {result.returncode}")

        with zipfile.ZipFile(temp_path, "r") as archive:
            bad_member = archive.testzip()
            names = set(archive.namelist())
        if bad_member is not None:
            raise RuntimeError(f"归档校验失败：{bad_member}")
        if names.intersection(members):
            raise RuntimeError("目标字段仍存在于临时归档")
        missing = REQUIRED_LEGACY_FIELDS.difference(names)
        if missing:
            raise RuntimeError(f"核心字段缺失：{sorted(missing)}")

        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"数据目录不存在：{data_dir}")

    files = find_npz_files(data_dir)
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"没有找到主 NPZ：{data_dir}")

    target_members = {f"{field}.npy" for field in args.fields}
    field_counts: Counter[str] = Counter()
    affected = 0
    removed_raw = 0
    removed_compressed = 0
    bad_files: list[tuple[Path, str]] = []

    mode = "执行删除" if args.apply else "仅审计"
    print(f"模式：{mode}")
    print(f"文件：{len(files)}")
    print(f"字段：{', '.join(args.fields)}")

    for index, path in enumerate(files, start=1):
        try:
            present, raw_bytes, compressed_bytes = inspect_archive(path, target_members)
        except (OSError, zipfile.BadZipFile) as exc:
            bad_files.append((path, str(exc)))
            print(f"损坏：{path}（{exc}）")
            continue
        if present:
            affected += 1
            removed_raw += raw_bytes
            removed_compressed += compressed_bytes
            field_counts.update(name.removesuffix(".npy") for name in present)
            if args.apply:
                prune_archive(path, present)

        if index % 500 == 0 or index == len(files):
            print(f"进度：{index}/{len(files)}，受影响 {affected}")

    print("\n字段计数：")
    for field in args.fields:
        print(f"  {field}: {field_counts[field]}")
    print(f"受影响文件：{affected}/{len(files)}")
    print(f"损坏文件：{len(bad_files)}")
    print(f"字段解压体积：{removed_raw / 1024**3:.2f} GiB")
    print(f"预计释放空间：{removed_compressed / 1024**3:.2f} GiB")
    if not args.apply:
        print("未修改文件；确认后加 --apply 执行。")


if __name__ == "__main__":
    main()
