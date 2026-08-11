"""视频数据转换和 OfflineDataset 兼容性测试。"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PYTORCH_ROOT = Path(__file__).resolve().parents[1]
CONVERTER = PYTORCH_ROOT / "aux_data" / "convert_npz_to_video.py"
sys.path.insert(0, str(PYTORCH_ROOT))


class VideoDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("ffmpeg") is None:
            raise unittest.SkipTest("系统没有 ffmpeg")
        encoders = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if "libx264" not in encoders:
            raise unittest.SkipTest("ffmpeg 没有 libx264")

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.input_dir = root / "input"
        self.output_dir = root / "output"
        track_dir = self.input_dir / "loc0" / "rec00"
        track_dir.mkdir(parents=True)

        frame_count = 40
        images = np.zeros((frame_count, 64, 80, 3), dtype=np.uint8)
        for index in range(frame_count):
            images[index, :, :, 1] = 40
            images[index, 20:35, 10 + index % 30 : 20 + index % 30] = (240, 30, 30)
        self.images = images
        self.source = track_dir / "track1.npz"
        np.savez_compressed(
            self.source,
            bev_images=images,
            actions=np.zeros((frame_count, 2), dtype=np.float32),
            rewards=np.zeros(frame_count, dtype=np.float32),
            dones=np.zeros(frame_count, dtype=bool),
            positions=np.zeros((frame_count, 2), dtype=np.float32),
            recording_id=np.asarray(0),
            track_id=np.asarray(1),
            location_id=np.asarray(0),
            road_mask=np.zeros((1,), dtype=np.uint8),
        )
        np.savez_compressed(
            track_dir / "track1_surrounding.npz",
            surrounding_positions=np.zeros((frame_count, 5, 2), dtype=np.float32),
            surrounding_velocities=np.zeros((frame_count, 5, 2), dtype=np.float32),
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_convert_and_load_video_sequence(self) -> None:
        subprocess.run(
            [
                sys.executable,
                str(CONVERTER),
                "--input-dir",
                str(self.input_dir),
                "--output-dir",
                str(self.output_dir),
                "--size",
                "64",
                "--gop",
                "10",
                "--threads",
                "1",
                "--verify-samples",
                "4",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        metadata = self.output_dir / "loc0" / "rec00" / "track1.npz"
        video = metadata.with_suffix(".mp4")
        surrounding = metadata.with_name("track1_surrounding.npz")
        self.assertTrue(video.is_file())
        self.assertTrue(surrounding.is_file())
        with np.load(metadata, allow_pickle=False) as data:
            self.assertNotIn("bev_images", data.files)
            self.assertNotIn("road_mask", data.files)
            self.assertEqual(data["bev_storage"].item(), "h264_video")
            self.assertEqual(int(data["video_frame_count"]), len(self.images))
            self.assertGreater(float(data["video_verify_psnr_db"]), 30.0)

        from training.offline_buffer import OfflineDataset

        dataset = OfflineDataset(
            str(self.output_dir), bev_size=64, seq_len=8, cache_size=2, skip_resize=True
        )
        self.assertEqual(len(dataset._file_list), 1)
        with np.load(metadata, allow_pickle=False) as data:
            decoded = dataset._read_bev_sequence(0, data, 5, 13)
        self.assertEqual(decoded.shape, (9, 64, 64, 3))

        obs, obs_next, actions, rewards, continues = dataset.sample(2)
        self.assertEqual(tuple(obs.shape), (2, 8, 3, 64, 64))
        self.assertEqual(tuple(obs_next.shape), (2, 8, 3, 64, 64))
        self.assertEqual(tuple(actions.shape), (2, 8, 2))
        self.assertEqual(tuple(rewards.shape), (2, 8))
        self.assertEqual(tuple(continues.shape), (2, 8))
        dataset.close()


if __name__ == "__main__":
    unittest.main()
