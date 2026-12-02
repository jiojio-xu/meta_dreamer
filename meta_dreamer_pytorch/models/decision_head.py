"""候选动作未来预测与决策评分头。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .world_model import JEPAPredictor


class CandidateDecisionHead(nn.Module):
    """为每条候选动作预测独立未来 latent 和决策分数。"""

    def __init__(
        self,
        feature_dim: int,
        horizon: int,
        action_dim: int = 2,
        hidden_dim: int = 512,
        risk_weight: float = 2.0,
        uncertainty_weight: float = 0.2,
        ignore_actions: bool = False,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.horizon = horizon
        self.action_dim = action_dim
        self.risk_weight = risk_weight
        self.uncertainty_weight = uncertainty_weight
        self.ignore_actions = ignore_actions
        self.predictor = JEPAPredictor(feature_dim, action_dim, k=horizon, hidden_dim=hidden_dim)
        self.scorer = nn.Sequential(
            nn.Linear(feature_dim * 2 + horizon * action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, feature: torch.Tensor, candidate_actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """feature: (B,F)，candidate_actions: (B,K,H,A)。"""
        if candidate_actions.ndim != 4:
            raise ValueError("candidate_actions 必须为 (B,K,H,A)")
        batch, candidates, horizon, action_dim = candidate_actions.shape
        if feature.shape != (batch, self.feature_dim):
            raise ValueError("feature 形状错误")
        if (horizon, action_dim) != (self.horizon, self.action_dim):
            raise ValueError("候选动作 horizon 或 action_dim 与模型不一致")

        repeated = feature[:, None].expand(-1, candidates, -1).reshape(-1, self.feature_dim)
        actions = candidate_actions.reshape(batch * candidates, -1)
        if self.ignore_actions:
            actions = torch.zeros_like(actions)
        future = self.predictor(repeated, actions)
        raw = self.scorer(torch.cat([repeated, future, actions], dim=-1))
        risk_logit, progress, value, log_variance = raw.unbind(dim=-1)
        log_variance = log_variance.clamp(-6.0, 4.0)
        risk = risk_logit.sigmoid()
        uncertainty = (0.5 * log_variance).exp()
        score = value + progress - self.risk_weight * risk - self.uncertainty_weight * uncertainty

        shape = (batch, candidates)
        return {
            "future_latent": future.reshape(batch, candidates, self.feature_dim),
            "risk_logit": risk_logit.reshape(shape),
            "risk": risk.reshape(shape),
            "progress": progress.reshape(shape),
            "value": value.reshape(shape),
            "log_variance": log_variance.reshape(shape),
            "uncertainty": uncertainty.reshape(shape),
            "score": score.reshape(shape),
        }

    @torch.no_grad()
    def select(self, feature: torch.Tensor, candidate_actions: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        output = self(feature, candidate_actions)
        index = output["score"].argmax(dim=1)
        selected = candidate_actions[torch.arange(len(index), device=index.device), index]
        return selected, output


def decision_head_loss(
    output: dict[str, torch.Tensor],
    *,
    future_latent: torch.Tensor,
    risky: torch.Tensor,
    progress: torch.Tensor,
    returns: torch.Tensor,
    ranking_margin: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    latent_error = (output["future_latent"] - future_latent).square().mean(dim=-1)
    latent_loss = (torch.exp(-output["log_variance"]) * latent_error + output["log_variance"]).mean()
    risk_loss = F.binary_cross_entropy_with_logits(output["risk_logit"], risky.float())
    progress_loss = F.smooth_l1_loss(output["progress"], progress)
    value_loss = F.smooth_l1_loss(output["value"], returns)

    return_delta = returns[:, :, None] - returns[:, None, :]
    score_delta = output["score"][:, :, None] - output["score"][:, None, :]
    mask = return_delta.abs() > ranking_margin
    ranking = F.softplus(-return_delta.sign() * score_delta)
    ranking_loss = ranking[mask].mean() if mask.any() else ranking.mean() * 0.0

    total = latent_loss + risk_loss + progress_loss + value_loss + ranking_loss
    metrics = {
        "loss": float(total.detach()),
        "latent_loss": float(latent_loss.detach()),
        "risk_loss": float(risk_loss.detach()),
        "progress_loss": float(progress_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "ranking_loss": float(ranking_loss.detach()),
    }
    return total, metrics
