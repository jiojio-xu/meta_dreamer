#!/usr/bin/env python3
"""Render posterior BEV reconstructions for a compact world-model checkpoint."""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import cv2
import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Render original/reconstruction comparison MP4")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=12.5)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    import sys
    sys.path.insert(0, str(root))
    from config import Config
    from models import WorldModel
    from models.encoder import Symlog

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    allowed = {field.name for field in dataclasses.fields(Config)}
    config = Config(**{key: value for key, value in checkpoint["config"].items() if key in allowed})
    model = WorldModel(config).cuda().eval()
    model.load_state_dict(checkpoint["world_model"], strict=True)
    with np.load(args.sequence, allow_pickle=False) as data:
        images = data["bev_images"].copy()
        actions = data["actions"].astype(np.float32)
    obs = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255.0).cuda()
    act = torch.from_numpy(actions).unsqueeze(1).cuda()
    with torch.no_grad():
        flat = obs
        if model.cnn_frontend is not None:
            flat = model.cnn_frontend(flat)
        embeds = model.encoder(flat).unsqueeze(1)
        initial = model.get_initial_state(1, obs.device)
        posts, _ = model.rssm.observe(embeds, act, initial)
        features = torch.stack([model.rssm.get_feature(post) for post in posts])[:, 0]
        reconstruction = model.decoder(features)
        reconstruction = Symlog().inverse(reconstruction).clamp(0, 1)
    reconstruction = (reconstruction.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    height, width = images.shape[1:3]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width * 2, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {args.output}")
    for index, (source, recon) in enumerate(zip(images, reconstruction)):
        canvas = np.concatenate([source, recon], axis=1)
        canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        cv2.rectangle(canvas, (0, 0), (width * 2, 24), (0, 0, 0), -1)
        cv2.putText(canvas, "original", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "posterior reconstruction (native decoder + L1)", (width + 8, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, .39, (90, 235, 255), 1, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()
    print(f"frames={len(images)} output={args.output}")


if __name__ == "__main__":
    main()
