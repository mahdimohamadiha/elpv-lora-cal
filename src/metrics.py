from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from src.dataset import CLASS_NAMES


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax in float64."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def compute_nll(logits: np.ndarray, labels: np.ndarray) -> float:
    probs = softmax_np(logits)
    y = np.asarray(labels, dtype=np.int64)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error with equal-width confidence bins."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray, num_classes: int = 4) -> float:
    """Multiclass Brier score: mean_i sum_c (p_ic - y_ic)^2."""
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    one_hot = np.zeros((len(y), num_classes), dtype=np.float64)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def evaluate_predictions(
    logits: np.ndarray,
    labels: np.ndarray,
    materials: Optional[np.ndarray] = None,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute complete classification and calibration metrics in float64."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    probs = softmax_np(logits)
    preds = np.argmax(probs, axis=1)

    per_class = f1_score(labels, preds, labels=[0, 1, 2, 3], average=None, zero_division=0)
    result: Dict[str, Any] = {
        "n_samples": int(len(labels)),
        "macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 6),
        "balanced_acc": round(float(balanced_accuracy_score(labels, preds)), 6),
        "overall_acc": round(float(accuracy_score(labels, preds)), 6),
        "per_class_f1": {name: round(float(val), 6) for name, val in zip(CLASS_NAMES, per_class)},
        "nll": round(compute_nll(logits, labels), 6),
        "ece": round(compute_ece(probs, labels, n_bins=n_bins), 6),
        "brier": round(compute_brier(probs, labels, num_classes=len(CLASS_NAMES)), 6),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2, 3]).tolist(),
    }

    if materials is not None:
        mat_arr = np.asarray([str(m).strip().lower() for m in materials])
        by_mat: Dict[str, Any] = {}
        for mtype in ("mono", "poly"):
            mask = mat_arr == mtype
            if int(np.sum(mask)) > 0:
                sub_probs = probs[mask]
                sub_preds = preds[mask]
                sub_labels = labels[mask]
                by_mat[mtype] = {
                    "n_samples": int(np.sum(mask)),
                    "macro_f1": round(
                        float(f1_score(sub_labels, sub_preds, average="macro", zero_division=0)), 6
                    ),
                    "balanced_acc": round(float(balanced_accuracy_score(sub_labels, sub_preds)), 6),
                    "overall_acc": round(float(accuracy_score(sub_labels, sub_preds)), 6),
                    "ece": round(compute_ece(sub_probs, sub_labels, n_bins=n_bins), 6),
                    "brier": round(
                        compute_brier(sub_probs, sub_labels, num_classes=len(CLASS_NAMES)), 6
                    ),
                }
        result["by_material"] = by_mat

    return result
