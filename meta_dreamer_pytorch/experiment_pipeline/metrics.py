"""不依赖 sklearn 的论文评测指标。"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np

from .schema import EpisodeRecord, Outcome


def _binary_arrays(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if labels.shape != scores.shape or not np.isin(labels, (0, 1)).all():
        raise ValueError("labels 和 scores 必须是等长二分类数组")
    if not np.isfinite(scores).all():
        raise ValueError("scores 含 NaN 或 Inf")
    return labels, scores


def binary_metrics(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> dict[str, float]:
    labels, scores = _binary_arrays(labels, scores)
    probabilities = np.clip(scores, 0.0, 1.0)
    positives = int(labels.sum())
    negatives = len(labels) - positives

    auroc = float("nan")
    if positives and negatives:
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=np.float64)
        sorted_scores = scores[order]
        start = 0
        while start < len(scores):
            end = start + 1
            while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
                end += 1
            ranks[order[start:end]] = (start + 1 + end) / 2.0
            start = end
        auroc = float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) /
                      (positives * negatives))

    auprc = float("nan")
    if positives:
        order = np.argsort(-scores, kind="mergesort")
        sorted_labels = labels[order]
        precision = np.cumsum(sorted_labels) / np.arange(1, len(labels) + 1)
        auprc = float(precision[sorted_labels == 1].sum() / positives)

    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    ece = 0.0
    for index in range(bins):
        mask = indices == index
        if mask.any():
            ece += float(mask.mean()) * abs(float(probabilities[mask].mean()) - float(labels[mask].mean()))
    return {
        "auroc": auroc,
        "auprc": auprc,
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "ece": ece,
    }


def candidate_ranking_metrics(
    scores: np.ndarray,
    returns: np.ndarray,
    risky: np.ndarray,
) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    returns = np.asarray(returns, dtype=np.float64)
    risky = np.asarray(risky, dtype=bool)
    if scores.ndim == 1:
        scores, returns, risky = scores[None], returns[None], risky[None]
    if scores.shape != returns.shape or scores.shape != risky.shape or scores.ndim != 2:
        raise ValueError("scores、returns、risky 必须为同形 (B, K)")

    top1 = np.mean(np.argmax(scores, axis=1) == np.argmax(returns, axis=1))
    correct = total = 0
    for sample_scores, sample_risk in zip(scores, risky):
        safe_scores = sample_scores[~sample_risk]
        risk_scores = sample_scores[sample_risk]
        if len(safe_scores) and len(risk_scores):
            comparison = safe_scores[:, None] - risk_scores[None, :]
            correct += int((comparison > 0).sum()) + 0.5 * int((comparison == 0).sum())
            total += comparison.size
    return {
        "top1_accuracy": float(top1),
        "safe_over_risky_accuracy": float(correct / total) if total else float("nan"),
    }


def summarize_episodes(records: Iterable[EpisodeRecord]) -> dict[str, float | int]:
    items = list(records)
    counts = Counter(record.outcome for record in items)
    total = len(items)
    result: dict[str, float | int] = {"episodes": total}
    for outcome in Outcome:
        result[outcome.value] = counts[outcome]
        result[f"{outcome.value}_rate"] = counts[outcome] / total if total else float("nan")
    result["mean_return"] = float(np.mean([record.return_value for record in items])) if items else float("nan")
    return result
