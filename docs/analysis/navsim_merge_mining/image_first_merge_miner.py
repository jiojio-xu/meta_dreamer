#!/usr/bin/env python3
import argparse
import csv
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class FrameScore:
    frame_idx: int
    image_relpath: str
    image_name: str
    score: float
    asymmetry: float
    diagonal_right: float
    diagonal_left: float
    edge_density: float


def _load_gray_small(image_path: str, width: int = 512) -> Optional[np.ndarray]:
    try:
        img = Image.open(image_path).convert("L")
    except Exception:
        return None
    w, h = img.size
    if w <= 0 or h <= 0:
        return None
    nh = int(h * (width / w))
    img = img.resize((width, nh), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def _frame_merge_score(gray: np.ndarray) -> Tuple[float, float, float, float, float]:
    """
    Image-only heuristic:
    - lane/marking edge density in lower ROI
    - left/right asymmetry (merge often appears one-sided)
    - diagonal edge orientation from shoulder side toward center
    """
    h, w = gray.shape
    y0 = int(h * 0.48)
    roi = gray[y0:, :]
    if roi.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # simple gradients
    gx = np.zeros_like(roi)
    gy = np.zeros_like(roi)
    gx[:, 1:-1] = (roi[:, 2:] - roi[:, :-2]) * 0.5
    gy[1:-1, :] = (roi[2:, :] - roi[:-2, :]) * 0.5
    mag = np.hypot(gx, gy)

    # bright line-ish mask
    bright = roi > np.quantile(roi, 0.70)
    strong_edge = mag > np.quantile(mag, 0.88)
    mask = bright & strong_edge
    edge_density = float(mask.mean())
    if edge_density < 0.01:
        return 0.0, 0.0, 0.0, 0.0, edge_density

    # left/right asymmetry around center, emphasize near bottom
    mid = w // 2
    left = mask[:, :mid]
    right = mask[:, mid:]
    left_d = float(left.mean())
    right_d = float(right.mean())
    asymmetry = abs(right_d - left_d) / (right_d + left_d + 1e-6)

    # orientation cue: right-side merge line often diagonally points to center
    # angle of gradient -> edge orientation proxy
    # use only masked pixels
    yy, xx = np.where(mask)
    if len(xx) == 0:
        return 0.0, asymmetry, 0.0, 0.0, edge_density
    gx_v = gx[yy, xx]
    gy_v = gy[yy, xx]
    ang = np.arctan2(gy_v, gx_v)

    # right-half "toward center" diagonal (roughly / in image coordinate)
    # left-half "toward center" diagonal (roughly \)
    right_sel = xx >= mid
    left_sel = xx < mid
    # soft bins
    # around -45deg and +135deg etc are rough diagonal; mirrored for left side
    right_diag = np.mean(np.cos(ang[right_sel] + np.pi / 4.0) ** 2) if np.any(right_sel) else 0.0
    left_diag = np.mean(np.cos(ang[left_sel] - np.pi / 4.0) ** 2) if np.any(left_sel) else 0.0

    # merge cue score: asymmetry + one-side diagonal dominance + enough edges
    one_side_diag = abs(right_diag - left_diag)
    score = 0.55 * asymmetry + 0.30 * one_side_diag + 0.15 * min(1.0, edge_density / 0.08)
    return float(score), float(asymmetry), float(right_diag), float(left_diag), float(edge_density)


def mine_scene(
    pkl_path: str,
    sensor_root: str,
    sample_every: int,
    max_frames: int,
) -> Optional[FrameScore]:
    with open(pkl_path, "rb") as f:
        frames = pickle.load(f)
    if not frames:
        return None

    best: Optional[FrameScore] = None
    checked = 0
    for i, fr in enumerate(frames):
        if i % sample_every != 0:
            continue
        cam = fr.get("cams", {}).get("CAM_F0", {})
        rel = cam.get("data_path", "")
        if not rel:
            continue
        img_path = os.path.join(sensor_root, rel)
        if not os.path.exists(img_path):
            continue
        g = _load_gray_small(img_path)
        if g is None:
            continue
        score, asym, dr, dl, den = _frame_merge_score(g)
        fs = FrameScore(
            frame_idx=i,
            image_relpath=rel,
            image_name=os.path.basename(rel),
            score=score,
            asymmetry=asym,
            diagonal_right=dr,
            diagonal_left=dl,
            edge_density=den,
        )
        if best is None or fs.score > best.score:
            best = fs
        checked += 1
        if checked >= max_frames:
            break
    return best


def main():
    parser = argparse.ArgumentParser(description="Image-first front-camera merge candidate miner.")
    parser.add_argument("--dataset-root", default="/Users/jiojio/navsim_workspace/dataset")
    parser.add_argument("--output-dir", default="/Users/jiojio/metadrive")
    parser.add_argument("--sample-every", type=int, default=8)
    parser.add_argument("--max-frames-per-scene", type=int, default=420)
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()

    logs_root = os.path.join(args.dataset_root, "navsim_logs", "mini", "mini")
    sensor_root = os.path.join(args.dataset_root, "sensor_blobs", "mini")
    os.makedirs(args.output_dir, exist_ok=True)

    rows: List[Dict] = []
    for fn in sorted(os.listdir(logs_root)):
        if not fn.endswith(".pkl"):
            continue
        scene = fn[:-4]
        pkl_path = os.path.join(logs_root, fn)
        best = mine_scene(
            pkl_path=pkl_path,
            sensor_root=sensor_root,
            sample_every=args.sample_every,
            max_frames=args.max_frames_per_scene,
        )
        if best is None:
            continue
        rows.append(
            {
                "scene_name": scene,
                "score": round(best.score, 6),
                "frame_idx": best.frame_idx,
                "image_name": best.image_name,
                "image_relpath": best.image_relpath,
                "asymmetry": round(best.asymmetry, 6),
                "diagonal_right": round(best.diagonal_right, 6),
                "diagonal_left": round(best.diagonal_left, 6),
                "edge_density": round(best.edge_density, 6),
            }
        )

    rows.sort(key=lambda x: x["score"], reverse=True)
    top = rows[: args.top_k]

    out_csv = os.path.join(args.output_dir, "image_first_merge_candidates.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "scene_name",
                "score",
                "frame_idx",
                "image_name",
                "image_relpath",
                "asymmetry",
                "diagonal_right",
                "diagonal_left",
                "edge_density",
            ],
        )
        w.writeheader()
        for r in top:
            w.writerow(r)

    print(f"[out] {out_csv}")
    print(f"[stats] scanned_scenes={len(rows)} top_k={len(top)}")
    for r in top[:10]:
        print(
            f"{r['scene_name']} score={r['score']:.4f} frame={r['frame_idx']} img={r['image_name']}"
        )


if __name__ == "__main__":
    main()
