#!/usr/bin/env python3
"""在预计算反事实 latent 上训练候选动作决策头。"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from experiment_pipeline.metrics import binary_metrics, candidate_ranking_metrics
from models.decision_head import CandidateDecisionHead, decision_head_loss


class CounterfactualDataset(Dataset):
    def __init__(self, data_dir: Path) -> None:
        self.files = sorted(data_dir.rglob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"未找到反事实 NPZ: {data_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        with np.load(self.files[index], allow_pickle=False) as data:
            collision = data["collision_horizon"] >= 0
            out_of_road = data["out_of_road_horizon"] >= 0
            return {
                "feature": torch.from_numpy(data["current_latent"].astype(np.float32)),
                "actions": torch.from_numpy(data["candidate_actions"].astype(np.float32)),
                "future": torch.from_numpy(data["real_next_latents"].astype(np.float32)),
                "risky": torch.from_numpy(np.logical_or(collision, out_of_road)),
                "progress": torch.from_numpy(data["progress"].astype(np.float32)),
                "returns": torch.from_numpy(data["returns"].astype(np.float32)),
            }


def move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def initialize_jepa(model: CandidateDecisionHead, checkpoint: Path) -> None:
    saved = torch.load(checkpoint, map_location="cpu")
    state = saved.get("world_model", saved)
    prefix = "jepa_predictor."
    predictor = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if not predictor:
        raise KeyError("checkpoint 中没有 jepa_predictor")
    model.predictor.load_state_dict(predictor)


@torch.no_grad()
def evaluate(
    model: CandidateDecisionHead,
    loader: DataLoader,
    device: torch.device,
    predictions_path: Path | None = None,
) -> dict[str, float]:
    model.eval()
    scores, returns, risky, risks, uncertainties = [], [], [], [], []
    latent_mse, latent_cosine = [], []
    for raw in loader:
        batch = move(raw, device)
        output = model(batch["feature"], batch["actions"])
        scores.append(output["score"].cpu().numpy())
        returns.append(batch["returns"].cpu().numpy())
        risky.append(batch["risky"].cpu().numpy())
        risks.append(output["risk"].cpu().numpy())
        uncertainties.append(output["uncertainty"].cpu().numpy())
        error = (output["future_latent"] - batch["future"]).square().mean(dim=-1)
        scale = batch["future"].square().mean(dim=-1).clamp_min(1e-6)
        latent_mse.append((error / scale).cpu().numpy())
        latent_cosine.append(torch.nn.functional.cosine_similarity(
            output["future_latent"], batch["future"], dim=-1
        ).cpu().numpy())
    score_array = np.concatenate(scores)
    return_array = np.concatenate(returns)
    risky_array = np.concatenate(risky)
    risk_array = np.concatenate(risks)
    uncertainty_array = np.concatenate(uncertainties)
    latent_mse_array = np.concatenate(latent_mse)
    latent_cosine_array = np.concatenate(latent_cosine)
    result = candidate_ranking_metrics(score_array, return_array, risky_array)
    result.update(binary_metrics(risky_array, risk_array))
    result["latent_normalized_mse"] = float(latent_mse_array.mean())
    result["latent_cosine"] = float(latent_cosine_array.mean())
    result["validation_states"] = int(score_array.shape[0])
    if predictions_path is not None:
        np.savez_compressed(
            predictions_path,
            score=score_array.astype(np.float32),
            risk=risk_array.astype(np.float32),
            uncertainty=uncertainty_array.astype(np.float32),
            returns=return_array.astype(np.float32),
            risky=risky_array,
            latent_normalized_mse=latent_mse_array.astype(np.float32),
            latent_cosine=latent_cosine_array.astype(np.float32),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="训练候选动作 future/risk/progress/value 头")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jepa-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--ignore-actions", action="store_true",
                        help="W1 消融：将动作置零，保留相同参数量")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    mps = getattr(torch.backends, "mps", None)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu")
    dataset = CounterfactualDataset(args.data_dir)
    sample = dataset[0]
    feature_dim = sample["feature"].shape[0]
    horizon = sample["actions"].shape[1]
    model = CandidateDecisionHead(
        feature_dim, horizon, hidden_dim=args.hidden_dim, ignore_actions=args.ignore_actions
    ).to(device)
    if args.jepa_checkpoint:
        initialize_jepa(model, args.jepa_checkpoint)

    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    split = max(1, int(0.8 * len(indices)))
    if split == len(indices) and len(indices) > 1:
        split -= 1
    train_loader = DataLoader(Subset(dataset, indices[:split]), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset, indices[split:] or indices[-1:]), batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best = -float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for raw in train_loader:
            batch = move(raw, device)
            output = model(batch["feature"], batch["actions"])
            loss, _ = decision_head_loss(
                output,
                future_latent=batch["future"],
                risky=batch["risky"],
                progress=batch["progress"],
                returns=batch["returns"],
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        metrics = evaluate(model, val_loader, device)
        print(json.dumps({"epoch": epoch, "train_loss": float(np.mean(losses)), **metrics}, ensure_ascii=False))
        if metrics["top1_accuracy"] >= best:
            best = metrics["top1_accuracy"]
            torch.save({
                "model": model.state_dict(),
                "config": {
                    "feature_dim": feature_dim,
                    "horizon": horizon,
                    "hidden_dim": args.hidden_dim,
                    "ignore_actions": args.ignore_actions,
                },
                "metrics": metrics,
            }, args.output)

    checkpoint = torch.load(args.output, map_location=device)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate(model, val_loader, device, args.output.parent / "predictions.npz")
    summary = {
        "method": "W1" if args.ignore_actions else "W4",
        "seed": args.seed,
        "feature_dim": int(feature_dim),
        "horizon": int(horizon),
        **metrics,
    }
    with (args.output.parent / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    with (args.output.parent / "validation_files.json").open("w", encoding="utf-8") as stream:
        json.dump([str(dataset.files[index]) for index in (indices[split:] or indices[-1:])],
                  stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
