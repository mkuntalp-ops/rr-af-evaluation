"""Window-level metrics and record-clustered bootstrap. Positive class: AF (1)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def confusion(y: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    return int((y & pred).sum()), int((~y & pred).sum()), int((~y & ~pred).sum()), int((y & ~pred).sum())


def _ratio(a: float, b: float) -> float:
    return a / b if b else np.nan


def threshold_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Undefined ratios (empty denominator) are NaN, not 0."""
    tp, fp, tn, fn = confusion(y, pred)
    sens, spec = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    f1_af, f1_non = _ratio(2 * tp, 2 * tp + fp + fn), _ratio(2 * tn, 2 * tn + fp + fn)
    mcc = _ratio(tp * tn - fp * fn, float(tp + fp) ** 0.5 * float(tp + fn) ** 0.5
                 * float(tn + fp) ** 0.5 * float(tn + fn) ** 0.5)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": _ratio(tp + tn, tp + fp + tn + fn), "sensitivity": sens, "specificity": spec,
        "ppv": _ratio(tp, tp + fp), "npv": _ratio(tn, tn + fn),
        "f1": f1_af, "macro_f1": (f1_af + f1_non) / 2, "mcc": mcc,
    }


class ClusterAUC:
    """ROC-AUC under integer record weights.

    wins[i, j] counts (positive in record i, negative in record j) pairs ranked correctly, ties as
    half. For weights w the AUC is w'.wins.w / (w'.n_pos * w'.n_neg), so a bootstrap draw costs one
    small matrix product instead of a pass over all windows.
    """

    def __init__(self, y: np.ndarray, score: np.ndarray, cluster: np.ndarray):
        y, score = np.asarray(y, bool), np.asarray(score, float)
        self.names, c = np.unique(np.asarray(cluster), return_inverse=True)
        k = len(self.names)
        self.n_pos, self.n_neg = np.bincount(c[y], minlength=k), np.bincount(c[~y], minlength=k)
        self.wins = np.zeros((k, k))
        for j in range(k):
            neg = np.sort(score[~y & (c == j)])
            pairs = (np.searchsorted(neg, score[y], "left") + np.searchsorted(neg, score[y], "right")) / 2
            self.wins[:, j] = np.bincount(c[y], pairs, minlength=k)

    def __call__(self, weights: np.ndarray | None = None) -> np.ndarray | float:
        """weights: None, (records,) or (draws, records)."""
        w = np.ones(len(self.names)) if weights is None else np.asarray(weights, float)
        num = np.einsum("...i,ij,...j->...", w, self.wins, w, optimize=True)
        den = (w @ self.n_pos) * (w @ self.n_neg)
        with np.errstate(invalid="ignore", divide="ignore"):
            auc = np.where(den > 0, num / den, np.nan)
        return float(auc) if auc.ndim == 0 else auc


def cluster_weights(n_clusters: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), n_boot)


def percentile_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return tuple(float(v) for v in np.nanquantile(values, [a, 1 - a]))


def summary(y: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y, int)
    return {
        "roc_auc": ClusterAUC(y, score, np.zeros(len(y)))(),
        "pr_auc": float(average_precision_score(y, score)) if y.any() else np.nan,
        "brier": float(np.mean((score - y) ** 2)),
        **threshold_metrics(y, score >= threshold),
    }
