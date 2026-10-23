# -*- coding: utf-8 -*-
"""
Created on Fri May 22 06:36:05 2026

@author: Ali Mehrabifard

Evaluation metrics for 24-hour hazard forecasting.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def _safe_auc(fn, y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(fn(y_true, y_score))
    except Exception:
        return float('nan')


def reliability_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if not np.any(mask):
            continue
        out.append({
            'bin_left': round(float(lo), 4),
            'bin_right': round(float(hi), 4),
            'count': int(mask.sum()),
            'mean_pred': round(float(np.mean(y_prob[mask])), 6),
            'obs_rate': round(float(np.mean(y_true[mask])), 6),
        })
    return out


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    table = reliability_table(y_true, y_prob, n_bins=n_bins)
    if not table:
        return float('nan')
    n = len(y_true)
    ece = 0.0
    for row in table:
        ece += (row['count'] / n) * abs(row['obs_rate'] - row['mean_pred'])
    return float(ece)


def recall_at_alert_budget(y_true: np.ndarray, y_prob: np.ndarray, budget: float) -> float:
    if len(y_true) == 0:
        return float('nan')
    k = max(1, int(math.ceil(len(y_true) * budget)))
    idx = np.argsort(-y_prob)[:k]
    positives = int(np.sum(y_true == 1))
    if positives == 0:
        return float('nan')
    return float(np.sum(y_true[idx] == 1) / positives)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    alert_budgets: tuple = (0.01, 0.05, 0.10),
) -> dict:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        'prevalence': round(float(np.mean(y_true)), 6),
        'pr_auc': round(_safe_auc(average_precision_score, y_true, y_prob), 6),
        'roc_auc': round(_safe_auc(roc_auc_score, y_true, y_prob), 6),
        'brier': round(float(brier_score_loss(y_true, y_prob)), 6),
        'log_loss': round(float(log_loss(y_true, y_prob, labels=[0, 1])), 6),
        'accuracy': round(float(accuracy_score(y_true, y_pred)), 6),
        'ece': round(float(expected_calibration_error(y_true, y_prob)), 6),
        'threshold': float(threshold),
        'reliability': reliability_table(y_true, y_prob),
    }
    for budget in alert_budgets:
        key = f"recall_at_{int(round(budget * 100))}pct_alerts"
        metrics[key] = round(float(recall_at_alert_budget(y_true, y_prob, budget)), 6)
    return metrics


def compute_multihead_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    thresholds: tuple,
    threshold: float = 0.5,
    alert_budgets: tuple = (0.01, 0.05, 0.10),
) -> dict:
    """Per-head metrics for K-head binary forecasting.

    y_true and y_prob have shape (N, K). Returns a dict keyed by threshold label
    (e.g. 'm1p0') plus 'mean_pr_auc' for the aggregate.
    """
    K = y_true.shape[1]
    results = {}
    for k in range(K):
        label = f"m{str(thresholds[k]).replace('.', 'p')}"
        results[label] = compute_binary_metrics(
            y_true[:, k], y_prob[:, k],
            threshold=threshold, alert_budgets=alert_budgets,
        )
    pr_aucs = [results[lbl]['pr_auc'] for lbl in results if not math.isnan(results[lbl]['pr_auc'])]
    results['mean_pr_auc'] = float(np.mean(pr_aucs)) if pr_aucs else float('nan')
    return results


def ranked_probability_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float)
    n_classes = y_prob.shape[1]
    one_hot = np.eye(n_classes, dtype=float)[y_true]
    cdf_true = np.cumsum(one_hot, axis=1)
    cdf_pred = np.cumsum(y_prob, axis=1)
    return float(np.mean(np.sum((cdf_pred - cdf_true) ** 2, axis=1) / (n_classes - 1)))


def compute_ordinal_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float)
    y_prob = np.clip(y_prob, 1e-6, 1.0)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    y_pred = np.argmax(y_prob, axis=1)
    return {
        'ordinal_accuracy': round(float(accuracy_score(y_true, y_pred)), 6),
        'ranked_probability_score': round(float(ranked_probability_score(y_true, y_prob)), 6),
        'ordinal_log_loss': round(float(log_loss(y_true, y_prob, labels=list(range(y_prob.shape[1])))), 6),
    }


def format_hazard_metrics_table(results: dict, task: str = 'binary') -> str:
    if task == 'binary':
        cols = ['pr_auc', 'brier', 'log_loss', 'roc_auc']
    else:
        cols = ['ordinal_accuracy', 'ranked_probability_score', 'ordinal_log_loss']
    header = f"{'Model':<24}" + "".join(f"{c:>18}" for c in cols)
    sep = "-" * len(header)
    lines = [header, sep]
    for model, metrics in results.items():
        row = f"{model:<24}" + "".join(f"{metrics.get(c, float('nan')):>18.6f}" for c in cols)
        lines.append(row)
    return "\n".join(lines)

