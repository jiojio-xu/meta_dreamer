"""
Offline Dataset: Loads pre-collected exiD data for world model training.

支持两种兼容格式：旧版单个 NPZ，或同名的轻量 NPZ + MP4。每个 NPZ 包含：
  bev_images:   (T, H, W, 3) uint8  — BEV RGB images
  actions:      (T, 2) float32       — [steering, throttle]
  rewards:      (T,)  float32        — heuristic reward
  dones:        (T,)  bool           — episode termination
  positions:    (T, 2) float32       — [x, y] (optional)
  lanelet_ids:  (T,)  int32          — lanelet IDs (optional)

Usage:
  loader = OfflineDataset(data_dir, bev_size=64, seq_len=50, cache_size=16)
  obs, actions, rewards, continues = loader.sample(batch_size)
"""

import os
import json
import glob
import numpy as np
import torch
import torch.nn.functional as F
from collections import deque


class OfflineDataset:
    def __init__(self, data_dir, bev_size=64, seq_len=50,
                 cache_size=32, device="cpu", preload=False,
                 skip_resize=False, return_phase_labels=False,
                 merge_zone_frames=20, return_speed_labels=False,
                 return_positions=False, traj_horizon=10,
                 return_surrounding_labels=False, n_surrounding=5,
                 merge_endpoints_path=None, merge_zone_radius=25.0,
                 file_manifest=None, manifest_split="train"):
        self.data_dir = data_dir
        self.bev_size = bev_size
        self.seq_len = seq_len
        self.device = device
        self.cache_size = cache_size
        self.preload = preload
        self.skip_resize = skip_resize
        self.return_phase_labels = return_phase_labels
        self.merge_zone_frames = merge_zone_frames
        self.return_speed_labels = return_speed_labels
        self.return_positions = return_positions
        self.traj_horizon = traj_horizon
        self.return_surrounding_labels = return_surrounding_labels
        self.n_surrounding = n_surrounding
        self.merge_zone_radius = merge_zone_radius
        self.file_manifest = file_manifest
        self.manifest_split = manifest_split
        self.reward_targets_valid = True

        # Load geometric merge endpoints (per-location fixed points)
        self._merge_endpoints = None
        if merge_endpoints_path and os.path.exists(merge_endpoints_path):
            with open(merge_endpoints_path) as f:
                ep_data = json.load(f)
            self._merge_endpoints = {}
            for loc_str, v in ep_data.items():
                eps = []
                for rg in v.get("ramp_groups", []):
                    for ep in rg.get("merge_endpoints", []):
                        eps.append((float(ep["x"]), float(ep["y"])))
                if eps:
                    self._merge_endpoints[int(loc_str)] = np.array(eps, dtype=np.float32)
            n_eps = sum(len(v) for v in self._merge_endpoints.values())
            print(f"[OfflineDataset] Loaded {n_eps} geometric merge endpoints from {merge_endpoints_path}")
        elif return_phase_labels:
            print("[OfflineDataset] WARNING: return_phase_labels=True but no merge_endpoints_path; "
                  "falling back to per-trajectory merge_frame_idx from npz")

        # A manifest takes precedence over globbing.  This is required for
        # compact PID caches: it prevents val/test files from entering train
        # sampling merely because they are stored below the same directory.
        if file_manifest:
            manifest_path = os.path.abspath(os.fspath(file_manifest))
            with open(manifest_path, encoding="utf-8") as stream:
                manifest = json.load(stream)
            try:
                entries = manifest["splits"][manifest_split]
            except KeyError as error:
                raise KeyError(f"Manifest {manifest_path} has no split {manifest_split!r}") from error
            sequence_root = manifest.get("sequence_root")
            if not sequence_root:
                raise ValueError(f"Manifest {manifest_path} is missing sequence_root")
            self._file_list = [
                os.path.join(sequence_root, entry["sequence_file"])
                for entry in entries
            ]
            missing = [path for path in self._file_list if not os.path.isfile(path)]
            if missing:
                raise FileNotFoundError(f"Manifest references missing sequence: {missing[0]}")
            self.reward_targets_valid = manifest.get("reward_contract") != "unlabeled_do_not_train_reward_head"
        else:
            # Only scan main trajectories, excluding neighbouring-vehicle sidecars.
            self._file_list = [
                path
                for path in sorted(glob.glob(
                    os.path.join(data_dir, "**", "track*.npz"), recursive=True
                ))
                if not path.endswith("_surrounding.npz")
            ]
        if not self._file_list:
            raise FileNotFoundError(f"No track*.npz found under {data_dir}")

        # File length index
        self._file_lengths = {}

        print(f"[OfflineDataset] {len(self._file_list)} files found")
        print(f"[OfflineDataset] File sample: {self._file_list[0]}")

        # 元数据和视频解码器分别使用 LRU 缓存。视频缓存仅在新格式下启用。
        self._cache = {}
        self._cache_q = deque(maxlen=cache_size)
        self._video_cache = {}
        self._video_cache_q = deque(maxlen=cache_size)

        if preload:
            self._preload_all()
        else:
            self._preloaded = None

    def _compute_geometric_merge_frame(self, positions):
        """Find the frame index where vehicle enters the merge zone.

        Uses distance to geometric merge endpoints (fixed per location).
        Returns the first frame where distance < merge_zone_radius.

        Args:
            positions: (T, 2) float32 array of [x, y]

        Returns:
            merge_frame: int, first frame in merge zone, or -1 if not found
        """
        if self._merge_endpoints is None:
            return -1

        T = positions.shape[0]
        # Try all locations — pick the one whose endpoints are closest overall
        best_merge_frame = -1
        best_min_dist = float("inf")

        for loc_id, endpoints in self._merge_endpoints.items():
            # (T, N_eps, 2) -> (T, N_eps)
            dists = np.linalg.norm(
                positions[:, None, :] - endpoints[None, :, :], axis=-1
            )
            min_dists = dists.min(axis=1)  # (T,) min dist to any endpoint of this loc

            # Vehicle must enter and exit the merge zone
            in_zone = min_dists < self.merge_zone_radius
            if in_zone.any():
                first_in = int(np.argmax(in_zone))  # first frame inside radius
                # Check if vehicle eventually passes through (min distance is reasonably small)
                zone_min = min_dists[in_zone].min()
                if zone_min < best_min_dist:
                    best_min_dist = zone_min
                    best_merge_frame = first_in

        return best_merge_frame

    def _preload_all(self):
        """Load all npz files into RAM. ~3GB for 6329 files, fits in 64GB HPC RAM."""
        import time
        t0 = time.time()
        self._preloaded = []
        skipped = 0
        for fidx, fpath in enumerate(self._file_list):
            try:
                data = dict(np.load(fpath))
                T = data["actions"].shape[0]
                if T < self.seq_len + 1:
                    skipped += 1
                    continue
                # 预处理 BEV：旧格式从 NPZ 读取，新格式顺序解码完整视频。
                bev_images = self._read_bev_sequence(fidx, data, 0, T - 1)
                bev = torch.from_numpy(bev_images).permute(0, 3, 1, 2).float()
                H, W = bev.shape[-2], bev.shape[-1]
                size = min(H, W)
                if H != W:
                    dh = (H - size) // 2
                    dw = (W - size) // 2
                    bev = bev[:, :, dh:dh + size, dw:dw + size]
                if size != self.bev_size:
                    bev = F.interpolate(bev, size=(self.bev_size, self.bev_size),
                                        mode='bilinear', align_corners=False)
                bev = bev.round().clamp(0, 255).to(torch.uint8)
                entry = {
                    "bev": bev,                    # (T, 3, H, W) uint8
                    "actions": data["actions"],    # (T, 2) float32
                    "rewards": data["rewards"],    # (T,) float32
                    "dones": data["dones"],        # (T,) bool
                }
                # Load positions once if needed for phase, speed, or trajectory labels
                need_pos = (self.return_phase_labels or self.return_speed_labels
                            or self.return_positions)
                if need_pos:
                    positions = data.get("positions", None)
                    if positions is not None and len(positions) > 1:
                        positions = positions.astype(np.float32)
                        if self.return_positions:
                            entry["positions"] = positions
                        if self.return_speed_labels:
                            deltas = np.diff(positions, axis=0)
                            speeds = np.linalg.norm(deltas, axis=1) / 0.04
                            speeds = np.concatenate([[speeds[0]], speeds])
                            entry["speeds"] = speeds.astype(np.float32)
                    elif self.return_speed_labels:
                        entry["speeds"] = np.zeros(entry["actions"].shape[0], dtype=np.float32)

                if self.return_phase_labels:
                    if positions is not None and len(positions) > 1:
                        geo_mf = self._compute_geometric_merge_frame(positions)
                        entry["merge_frame_idx"] = geo_mf
                    else:
                        entry["merge_frame_idx"] = int(data.get("merge_frame_idx", -1))
                if self.return_surrounding_labels:
                    surr_path = fpath.replace('.npz', '_surrounding.npz')
                    if os.path.exists(surr_path):
                        surr_data = np.load(surr_path)
                        surr_pos = surr_data['surrounding_positions']  # (T, N, 2)
                        surr_vel = surr_data['surrounding_velocities']  # (T, N, 2)
                        entry["surrounding"] = np.concatenate([surr_pos, surr_vel], axis=-1).astype(np.float32)
                self._preloaded.append(entry)
            except Exception:
                skipped += 1
        self._preload_lengths = [d["actions"].shape[0] for d in self._preloaded]
        total_frames = sum(self._preload_lengths)
        mem_mb = sum(d["bev"].numel() for d in self._preloaded) / 1e6  # uint8 = 1 byte/element
        # 图片已进入内存，关闭预加载期间使用的 NPZ/视频文件句柄。
        self.close()
        print(f"[OfflineDataset] Preloaded {len(self._preloaded)} files "
              f"({total_frames} frames, ~{mem_mb:.0f}MB) in {time.time()-t0:.1f}s "
              f"(skipped {skipped})")

    def __len__(self):
        if self.preload:
            return len(self._preloaded)
        return len(self._file_list)

    def _get_file_len(self, fidx):
        """Lazily get the number of frames in a file."""
        if fidx not in self._file_lengths:
            try:
                with np.load(self._file_list[fidx], mmap_mode='r') as d:
                    self._file_lengths[fidx] = d["actions"].shape[0]
            except Exception:
                self._file_lengths[fidx] = 0
        return self._file_lengths[fidx]

    def _load_file(self, fidx):
        """Load npz file with LRU cache (mmap mode for lazy IO)."""
        if fidx in self._cache:
            return self._cache[fidx]
        # mmap_mode='r' defers reads until specific arrays/indices are accessed
        data = np.load(self._file_list[fidx], mmap_mode='r')
        if len(self._cache_q) >= self.cache_size:
            old = self._cache_q.popleft()
            # Close mmap before evicting
            if hasattr(self._cache[old], 'close'):
                try:
                    self._cache[old].close()
                except Exception:
                    pass
            del self._cache[old]
        self._cache[fidx] = data
        self._cache_q.append(fidx)
        return data

    @staticmethod
    def _metadata_scalar(data, key, default=None):
        if key not in data:
            return default
        value = data[key]
        return value.item() if getattr(value, "ndim", 1) == 0 else value

    def _video_path(self, fidx, data):
        metadata_path = self._file_list[fidx]
        video_name = self._metadata_scalar(data, "video_file", None)
        if isinstance(video_name, bytes):
            video_name = video_name.decode("utf-8")
        if video_name:
            video_path = str(video_name)
            if not os.path.isabs(video_path):
                video_path = os.path.join(os.path.dirname(metadata_path), video_path)
        else:
            video_path = os.path.splitext(metadata_path)[0] + ".mp4"
        return video_path

    def _get_video_capture(self, fidx, data):
        """取得可随机定位的 OpenCV 视频解码器，并按 LRU 回收文件句柄。"""
        if fidx in self._video_cache:
            return self._video_cache[fidx]

        import cv2

        video_path = self._video_path(fidx, data)
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"无法打开 BEV 视频：{video_path}")
        if len(self._video_cache_q) >= self.cache_size:
            old = self._video_cache_q.popleft()
            self._video_cache.pop(old).release()
        self._video_cache[fidx] = capture
        self._video_cache_q.append(fidx)
        return capture

    def _read_video_frames(self, fidx, data, start, end):
        """按闭区间 [start, end] 解码 RGB 帧。GOP=25 时最多回溯约一秒。"""
        import cv2

        capture = self._get_video_capture(fidx, data)
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        frames = []
        for frame_index in range(start, end + 1):
            ok, frame_bgr = capture.read()
            if not ok:
                raise RuntimeError(
                    f"视频解码失败：{self._video_path(fidx, data)} 第 {frame_index} 帧"
                )
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        return np.stack(frames)

    def _read_bev_sequence(self, fidx, data, start, end):
        if "bev_images" in data:
            return np.ascontiguousarray(data["bev_images"][start:end + 1])
        storage = self._metadata_scalar(data, "bev_storage", "")
        if storage not in ("h264_video", "hevc_video"):
            raise KeyError(
                f"{self._file_list[fidx]} 既没有 bev_images，也不是受支持的视频格式"
            )
        return self._read_video_frames(fidx, data, start, end)

    def close(self):
        for data in self._cache.values():
            if hasattr(data, "close"):
                data.close()
        self._cache.clear()
        self._cache_q.clear()
        for capture in self._video_cache.values():
            capture.release()
        self._video_cache.clear()
        self._video_cache_q.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def sample(self, batch_size):
        """Sample random sequences. Uses preloaded data if available (fast)."""
        if self.preload:
            return self._sample_preloaded(batch_size)
        batch_obs = []
        batch_act = []
        batch_rew = []
        batch_con = []
        batch_phase = []
        batch_speed = []
        batch_positions = []
        batch_surrounding = []

        # Need seq_len+H+1 frames for trajectory labels (H future frames per feature)
        min_frames = self.seq_len + 1
        if self.return_positions:
            min_frames = max(min_frames, self.seq_len + self.traj_horizon + 1)

        for _ in range(batch_size):
            # Pick a random file with valid length
            for _ in range(50):  # max retries
                fidx = np.random.randint(0, len(self._file_list))
                T = self._get_file_len(fidx)
                if T >= min_frames:
                    break
            else:
                raise RuntimeError("No valid files found after 50 retries")

            # Reserve future frames only when a trajectory/curvature target
            # actually consumes them.  Previously every visual-only sequence
            # implicitly reserved ``traj_horizon`` (often 125 frames), which
            # made valid short merge episodes unsampleable.
            future_frames = self.traj_horizon if self.return_positions else 0
            max_start_exclusive = T - self.seq_len - future_frames
            if max_start_exclusive <= 0:
                raise RuntimeError(
                    f"Selected sequence has no valid start: T={T}, seq_len={self.seq_len}, "
                    f"future_frames={future_frames}"
                )
            start = np.random.randint(0, max_start_exclusive)
            end = start + self.seq_len
            data = self._load_file(fidx)

            # Extract sequence: need seq_len+1 frames (obs at t and t+1)
            bev_seq = self._read_bev_sequence(fidx, data, start, end)
            act_seq = data["actions"][start:end]              # (seq_len, 2)
            rew_seq = data["rewards"][start:end]              # (seq_len,)
            don_seq = data["dones"][start:end]                # (seq_len,)

            # Resize BEV images: (T, H, W, 3) -> (T, 3, H, W), normalize [0,255] -> [0,1]
            bev_tensor = torch.from_numpy(bev_seq).permute(0, 3, 1, 2).float() / 255.0

            # Center-crop to square to preserve aspect ratio
            H, W = bev_tensor.shape[-2], bev_tensor.shape[-1]
            size = min(H, W)
            if H != W:
                dh = (H - size) // 2
                dw = (W - size) // 2
                bev_tensor = bev_tensor[:, :, dh:dh + size, dw:dw + size]

            # Resize to target (unless using CNN frontend, which handles downsampling)
            if not self.skip_resize and size != self.bev_size:
                bev_tensor = F.interpolate(
                    bev_tensor, size=(self.bev_size, self.bev_size),
                    mode='bilinear', align_corners=False
                )

            batch_obs.append(bev_tensor)
            batch_act.append(torch.from_numpy(act_seq))
            batch_rew.append(torch.from_numpy(rew_seq))
            batch_con.append(torch.from_numpy(~don_seq).float())

            if self.return_phase_labels:
                # Use geometric merge frame (distance to fixed endpoints) when available
                positions = data.get("positions", None)
                if positions is not None and len(positions) > 1:
                    geo_mf = self._compute_geometric_merge_frame(positions)
                else:
                    geo_mf = -1
                if geo_mf < 0:
                    # Fallback to per-trajectory merge_frame_idx from npz
                    geo_mf = int(data.get("merge_frame_idx", -1) if "merge_frame_idx" in data else -1)
                frames = np.arange(start, end)
                phase = np.zeros(self.seq_len, dtype=np.int64)
                if geo_mf >= 0:
                    phase[frames >= geo_mf] = 1                         # merge-zone
                    phase[frames >= geo_mf + self.merge_zone_frames] = 2  # post-merge
                batch_phase.append(torch.from_numpy(phase))

            if self.return_speed_labels:
                positions = data.get("positions", None)
                if positions is not None:
                    p_slice = positions[start:end]
                    if len(p_slice) > 1:
                        deltas = np.diff(p_slice, axis=0)
                        speeds = np.linalg.norm(deltas, axis=1) / 0.04
                        speeds = np.concatenate([[speeds[0]], speeds])
                    else:
                        speeds = np.zeros(len(p_slice), dtype=np.float32)
                else:
                    speeds = np.zeros(self.seq_len, dtype=np.float32)
                batch_speed.append(torch.from_numpy(speeds.astype(np.float32)))

            if self.return_positions:
                positions = data.get("positions", None)
                if positions is not None:
                    pos_end = end + self.traj_horizon + 1  # +1 for heading computation safety
                    p_slice = positions[start:pos_end]
                else:
                    p_slice = np.zeros((self.seq_len + self.traj_horizon + 1, 2), dtype=np.float32)
                batch_positions.append(torch.from_numpy(p_slice.astype(np.float32)))

            if self.return_surrounding_labels:
                surr_path = self._file_list[fidx].replace('.npz', '_surrounding.npz')
                if os.path.exists(surr_path):
                    surr_data = np.load(surr_path)
                    surr_pos = surr_data['surrounding_positions'][start:end]  # (L, N, 2)
                    surr_vel = surr_data['surrounding_velocities'][start:end]  # (L, N, 2)
                    surr = np.concatenate([surr_pos, surr_vel], axis=-1)  # (L, N, 4)
                else:
                    surr = np.zeros((self.seq_len, self.n_surrounding, 4), dtype=np.float32)
                batch_surrounding.append(torch.from_numpy(surr))

        # Stack
        obs = torch.stack([b[:-1] for b in batch_obs])
        obs = torch.stack([b[:-1] for b in batch_obs])        # t, ..., t+L-1
        obs_next = torch.stack([b[1:] for b in batch_obs])    # t+1, ..., t+L
        actions = torch.stack(batch_act)
        rewards = torch.stack(batch_rew)
        continues = torch.stack(batch_con)

        result = (obs, obs_next, actions, rewards, continues)
        if self.return_phase_labels:
            result += (torch.stack(batch_phase),)
        if self.return_speed_labels:
            result += (torch.stack(batch_speed),)
        if self.return_positions:
            result += (torch.stack(batch_positions),)
        if self.return_surrounding_labels:
            result += (torch.stack(batch_surrounding),)
        return result

    def _sample_preloaded(self, batch_size):
        """Fast sample from preloaded in-memory data. Normalize on-the-fly."""
        batch_obs = []
        batch_act = []
        batch_rew = []
        batch_con = []
        batch_phase = []
        batch_speed = []
        batch_positions = []
        batch_surrounding = []

        min_preload_frames = self.seq_len + 1
        if self.return_positions:
            min_preload_frames = max(min_preload_frames, self.seq_len + self.traj_horizon + 1)

        n = len(self._preloaded)
        for _ in range(batch_size):
            fidx = np.random.randint(0, n)
            ep = self._preloaded[fidx]
            T = self._preload_lengths[fidx]
            start = np.random.randint(0, T - min_preload_frames)
            end = start + self.seq_len

            bev_seq = ep["bev"][start:end + 1]  # uint8
            act_seq = torch.from_numpy(ep["actions"][start:end])
            rew_seq = torch.from_numpy(ep["rewards"][start:end])
            don_seq = ep["dones"][start:end]

            batch_obs.append(bev_seq)
            batch_act.append(act_seq)
            batch_rew.append(rew_seq)
            batch_con.append(torch.from_numpy(~don_seq).float())

            if self.return_phase_labels:
                mf = ep.get("merge_frame_idx", -1)
                frames = np.arange(start, end)
                phase = np.zeros(self.seq_len, dtype=np.int64)
                if mf >= 0:
                    phase[frames >= mf] = 1                         # merge-zone
                    phase[frames >= mf + self.merge_zone_frames] = 2  # post-merge (applied after, not overwritten)
                batch_phase.append(torch.from_numpy(phase))

            if self.return_speed_labels:
                speeds = ep.get("speeds", None)
                if speeds is not None:
                    batch_speed.append(torch.from_numpy(speeds[start:end].copy()))
                else:
                    batch_speed.append(torch.zeros(self.seq_len))

            if self.return_positions:
                positions = ep.get("positions", None)
                if positions is not None:
                    pos_end = end + self.traj_horizon + 1
                    p_slice = positions[start:pos_end]
                else:
                    p_slice = np.zeros((self.seq_len + self.traj_horizon + 1, 2), dtype=np.float32)
                batch_positions.append(torch.from_numpy(p_slice.copy() if isinstance(p_slice, np.ndarray) else p_slice))

            if self.return_surrounding_labels:
                surr = ep.get("surrounding", None)
                if surr is not None:
                    batch_surrounding.append(torch.from_numpy(surr[start:end].copy()))
                else:
                    batch_surrounding.append(torch.zeros(self.seq_len, self.n_surrounding, 4))

        # Stack then normalize to float [0,1] (single op, fast on CPU)
        obs = torch.stack([b[:-1] for b in batch_obs]).float() / 255.0
        obs_next = torch.stack([b[1:] for b in batch_obs]).float() / 255.0
        actions = torch.stack(batch_act)
        rewards = torch.stack(batch_rew)
        continues = torch.stack(batch_con)

        result = (obs, obs_next, actions, rewards, continues)
        if self.return_phase_labels:
            result += (torch.stack(batch_phase),)
        if self.return_speed_labels:
            result += (torch.stack(batch_speed),)
        if self.return_positions:
            result += (torch.stack(batch_positions),)
        if self.return_surrounding_labels:
            result += (torch.stack(batch_surrounding),)
        return result

    def sample_start_obs(self, batch_size):
        """Sample starting observations + GT action for imagination training.

        Returns:
            obs: (batch, 3, H, W) float [0,1] — first frame per sample.
            action: (batch, 2) float — GT action at first frame.
        """
        obs, _, actions, _, _ = self.sample(batch_size)
        return obs[:, 0], actions[:, 0]  # (B, 3, H, W), (B, 2)


def load_all_episodes(data_dir, bev_size=64):
    """
    Load all episodes at once into memory (for small datasets or debugging).
    Returns list of (obs, actions, rewards, dones) tensors.
    """
    loader = OfflineDataset(data_dir, bev_size=bev_size, seq_len=1, cache_size=2)
    episodes = []
    for fidx, fpath in enumerate(loader._file_list):
        try:
            data = loader._load_file(fidx)
            T = data["actions"].shape[0]
            if T < 2:
                continue
            bev_images = loader._read_bev_sequence(fidx, data, 0, T - 1)
            bev_tensor = torch.from_numpy(bev_images).permute(0, 3, 1, 2).float() / 255.0
            H, W = bev_tensor.shape[-2:]
            if H != W:
                size = min(H, W)
                dh = (H - size) // 2
                dw = (W - size) // 2
                bev_tensor = bev_tensor[:, :, dh:dh + size, dw:dw + size]
            if bev_tensor.shape[-1] != bev_size:
                bev_tensor = F.interpolate(
                    bev_tensor, size=(bev_size, bev_size),
                    mode='bilinear', align_corners=False
                )
            episodes.append((
                bev_tensor,
                torch.from_numpy(data["actions"]).float(),
                torch.from_numpy(data["rewards"]).float(),
                torch.from_numpy(data["dones"]),
            ))
        except Exception as e:
            print(f"  [WARN] Failed to load {fpath}: {e}")
    return episodes


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "/Users/jiojio/metadrive/mirro_data_map/exid_dreamer_data"
    print(f"Testing OfflineDataset: {data_dir}")

    loader = OfflineDataset(data_dir, bev_size=64, seq_len=50)
    obs, obs_next, actions, rewards, continues = loader.sample(4)

    print(f"\nSample shapes:")
    print(f"  obs:       {obs.shape}       (B, seq_len, 3, H, W)")
    print(f"  obs_next:  {obs_next.shape}")
    print(f"  actions:   {actions.shape}   (B, seq_len, 2)")
    print(f"  rewards:   {rewards.shape}        (B, seq_len)")
    print(f"  continues: {continues.shape}      (B, seq_len)")
    print(f"\nReward stats: min={rewards.min():.2f}, max={rewards.max():.2f}, mean={rewards.mean():.2f}")
