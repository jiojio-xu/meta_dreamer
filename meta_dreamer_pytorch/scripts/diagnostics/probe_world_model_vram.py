#!/usr/bin/env python3
"""Measure a single world-model training step on the active CUDA device.

This is a synthetic-data diagnostic: it measures the model's memory envelope
without reading exiD files or changing a checkpoint.  It is deliberately kept
separate from throughput benchmarking because storage and video decoding are
different bottlenecks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import Config
from models import WorldModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic single-step VRAM probe for the exiD world model")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=160,
                        help="Square BEV size after dataset crop/resize.")
    parser.add_argument("--decoder-free", action="store_true",
                        help="Measure the Barlow/JEPA-style objective without pixel reconstruction.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for a VRAM probe")
    if args.batch_size < 1 or args.seq_len < 2:
        raise ValueError("batch-size must be >= 1 and seq-len must be >= 2")
    cfg = Config()
    if args.image_size % cfg.cnn_factor:
        raise ValueError(f"image-size must be divisible by cnn_factor={cfg.cnn_factor}")
    cfg.bev_size = args.image_size
    cfg.batch_size = args.batch_size
    cfg.batch_length = args.seq_len
    cfg.use_decoder = not args.decoder_free
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = WorldModel(cfg).to(device).train()
    observations = torch.rand(
        args.seq_len, args.batch_size, cfg.input_channels, args.image_size, args.image_size, device=device
    )
    actions = torch.randn(args.seq_len, args.batch_size, cfg.action_dim, device=device)
    rewards = torch.zeros(args.seq_len, args.batch_size, device=device)
    continues = torch.ones(args.seq_len, args.batch_size, device=device)
    loss, metrics = model.compute_world_loss(
        observations, actions, rewards, continues, model.get_initial_state(args.batch_size, device)
    )
    loss.backward()
    torch.cuda.synchronize(device)

    result = {
        "kind": "synthetic_single_step_world_model_vram_probe",
        "device": torch.cuda.get_device_name(device),
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "image_size": args.image_size,
        "decoder_free": args.decoder_free,
        "loss": float(loss.detach().cpu()),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
        "regularization": metrics.get("reg_type"),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
