"""Evaluation metrics, post-hoc validation temperature scaling, and
selective-prediction (abstention) metrics for Fault-Tolerant Crop Diagnosis.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, recall_score


def fit_temperature(logits_val: torch.Tensor, y_val: torch.Tensor) -> float:
    """Fit 1-parameter temperature scalar T > 0 on validation logits only (NLL minimization)."""
    device = logits_val.device
    log_t = nn.Parameter(torch.zeros(1, device=device))
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)
    logits_detached = logits_val.detach()
    y_detached = y_val.detach()

    def closure():
        optimizer.zero_grad()
        t = torch.exp(log_t).clamp(0.05, 10.0)
        loss = F.cross_entropy(logits_detached / t, y_detached)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).clamp(0.05, 10.0).item())


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if mask.any():
            ece += (mask.sum() / n) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_classification_metrics(
    logits: np.ndarray,
    y_true: np.ndarray,
    classes: list[str],
    temperature: float = 1.0,
    uncertainty: np.ndarray | None = None,
) -> dict[str, float]:
    scaled = logits / max(temperature, 0.05)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, labels=list(range(len(classes))), average="macro", zero_division=0))
    ece = compute_ece(probs, y_true)

    # Stage-specific recall (trailing digit: 0=Healthy, 1=Early, 2=Mid, 3=Severe)
    stages = np.array([int(classes[idx].split("_")[-1]) for idx in y_true])
    pred_stages = np.array([int(classes[idx].split("_")[-1]) for idx in preds])
    early_mask = stages == 1
    severe_mask = stages == 3
    early_rec = float((preds[early_mask] == y_true[early_mask]).mean()) if early_mask.any() else float("nan")
    severe_rec = float((preds[severe_mask] == y_true[severe_mask]).mean()) if severe_mask.any() else float("nan")

    # Selective prediction / Abstention metrics (Risk-Coverage AURC & Acc@80% coverage)
    if uncertainty is None:
        # Default baseline uncertainty: 1 - max softmax probability
        uncertainty = 1.0 - probs.max(axis=1)

    order = np.argsort(uncertainty)  # most certain first
    correct_sorted = (preds[order] == y_true[order]).astype(np.float64)
    cum_acc = np.cumsum(correct_sorted) / np.arange(1, len(y_true) + 1)
    cum_risk = 1.0 - cum_acc
    aurc = float(np.mean(cum_risk))

    n80 = max(1, int(round(0.80 * len(y_true))))
    n90 = max(1, int(round(0.90 * len(y_true))))
    acc_at_80cov = float(correct_sorted[:n80].mean())
    acc_at_90cov = float(correct_sorted[:n90].mean())

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "early_stage_recall": early_rec,
        "severe_stage_recall": severe_rec,
        "ece": ece,
        "aurc": aurc,
        "selective_acc_90cov": acc_at_90cov,
        "selective_acc_80cov": acc_at_80cov,
    }
