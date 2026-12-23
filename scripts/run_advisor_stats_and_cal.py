#!/usr/bin/env python3
"""Advisor-Revision Statistical Significance, Multi-Seed, Register Ablation & Calibration Analysis.

Addresses Dr. Bahaghighat's methodological comments on ELPV-LoRA-Cal:
  - Comment #2: Multi-seed stability (3 seeds x 5 folds = 15 folds for dinov2_lora_la_tau05)
  - Comment #6: Calibration granularity (ECE for M in {5,10,15,20,25}, Adaptive ECE-15,
                Classwise-ECE, per-class calibration, and Mono-Si vs. Poly-Si reliability bins)
  - Comment #8: Controlled register-token ablation (4 registers vs. 0 registers)
  - Comment #9: Paired statistical significance (fold-level paired t-test & Wilcoxon signed-rank,
                10,000x paired stratified bootstrap 95% CIs on N=2,624 OOF cells, McNemar test)

Reads completed runs from ``outputs/runs/<exp_name>/`` and writes JSON + CSV tables to
``outputs/advisor_revisions/``. Runs entirely on CPU in ~15-30 seconds.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scipy.optimize import minimize_scalar

CLASS_NAMES = ["0.0", "0.33", "0.67", "1.0"]

try:
    from src.calibration import TemperatureScaler as _TorchTemperatureScaler
except Exception:
    _TorchTemperatureScaler = None

def _confusion_matrix_np(labels: np.ndarray, preds: np.ndarray, num_classes: int = 4) -> np.ndarray:
    return np.bincount(labels * num_classes + preds, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def _classification_metrics_np(labels: np.ndarray, preds: np.ndarray, num_classes: int = 4):
    cm = _confusion_matrix_np(labels, preds, num_classes)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_pos = cm.sum(axis=0).astype(np.float64)
    denom = 2.0 * tp + (pred_pos - tp) + (support - tp)
    per_class_f1 = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    present = support > 0
    macro_f1 = float(np.mean(per_class_f1))
    bal_acc = float(np.mean(tp[present] / support[present])) if np.any(present) else 0.0
    acc = float(tp.sum() / max(cm.sum(), 1))
    return macro_f1, bal_acc, acc, per_class_f1, cm


def softmax_np(logits: np.ndarray) -> np.ndarray:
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
        mask = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray, num_classes: int = 4) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    one_hot = np.zeros((len(y), num_classes), dtype=np.float64)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def evaluate_predictions(logits: np.ndarray, labels: np.ndarray, materials=None, n_bins: int = 15) -> Dict[str, Any]:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    probs = softmax_np(logits)
    preds = np.argmax(probs, axis=1)
    macro_f1, bal_acc, acc, per_class, cm = _classification_metrics_np(labels, preds, num_classes=4)
    res: Dict[str, Any] = {
        "n_samples": int(len(labels)),
        "macro_f1": round(macro_f1, 6),
        "balanced_acc": round(bal_acc, 6),
        "overall_acc": round(acc, 6),
        "per_class_f1": {name: round(float(val), 6) for name, val in zip(CLASS_NAMES, per_class)},
        "nll": round(compute_nll(logits, labels), 6),
        "ece": round(compute_ece(probs, labels, n_bins=n_bins), 6),
        "brier": round(compute_brier(probs, labels, num_classes=4), 6),
        "confusion_matrix": cm.tolist(),
    }
    if materials is not None:
        mat_arr = np.asarray([str(m).strip().lower() for m in materials])
        by_mat: Dict[str, Any] = {}
        for mtype in ("mono", "poly"):
            mask = mat_arr == mtype
            if int(np.sum(mask)) > 0:
                m_f1, m_bacc, m_acc, _, _ = _classification_metrics_np(labels[mask], preds[mask], num_classes=4)
                by_mat[mtype] = {
                    "n_samples": int(np.sum(mask)),
                    "macro_f1": round(m_f1, 6),
                    "balanced_acc": round(m_bacc, 6),
                    "overall_acc": round(m_acc, 6),
                    "ece": round(compute_ece(probs[mask], labels[mask], n_bins=n_bins), 6),
                    "brier": round(compute_brier(probs[mask], labels[mask], num_classes=4), 6),
                }
        res["by_material"] = by_mat
    return res


class TemperatureScaler:
    def __init__(self, init_temp: float = 1.0):
        self.init_temp = init_temp
        self.temperature = init_temp

    def fit(self, logits: np.ndarray, labels: np.ndarray, max_iter: int = 100) -> Dict[str, float]:
        if _TorchTemperatureScaler is not None:
            ts = _TorchTemperatureScaler(init_temp=self.init_temp)
            info = ts.fit(logits, labels, max_iter=max_iter)
            self.temperature = float(info["temperature"])
            return info
        res = minimize_scalar(
            lambda t: compute_nll(logits / t, labels),
            bounds=(0.05, 10.0),
            method="bounded",
        )
        self.temperature = float(res.x)
        return {"temperature": self.temperature}


# ---------------------------------------------------------------------------
# Calibration Granularity Helpers (Comment #6)
# ---------------------------------------------------------------------------
def compute_adaptive_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Equal-mass (quantile) Adaptive Expected Calibration Error (AECE)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    order = np.argsort(confidences)
    conf_sorted = confidences[order]
    acc_sorted = accuracies[order]
    n = len(labels)
    if n == 0:
        return 0.0

    # Split sorted samples into n_bins roughly equal-sized chunks
    splits = np.array_split(np.arange(n), min(n_bins, n))
    aece = 0.0
    for idx in splits:
        if len(idx) == 0:
            continue
        aece += (len(idx) / n) * abs(float(np.mean(acc_sorted[idx])) - float(np.mean(conf_sorted[idx])))
    return float(aece)


def compute_classwise_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Classwise ECE (Kull et al.) + per-class binary ECE and per-class Brier score."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n, num_classes = probs.shape
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    per_class_stats: Dict[str, Dict[str, float]] = {}
    class_eces: List[float] = []
    for c in range(num_classes):
        p_c = probs[:, c]
        y_c = (labels == c).astype(np.float64)
        ece_c = 0.0
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            mask = (p_c >= lo) & (p_c <= hi) if i == 0 else (p_c > lo) & (p_c <= hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                ece_c += (cnt / n) * abs(float(np.mean(y_c[mask])) - float(np.mean(p_c[mask])))
        brier_c = float(np.mean((p_c - y_c) ** 2))
        aece_c = 0.0
        order = np.argsort(p_c)
        for idx in np.array_split(order, min(n_bins, n)):
            if len(idx) > 0:
                aece_c += (len(idx) / n) * abs(float(np.mean(y_c[idx])) - float(np.mean(p_c[idx])))
        class_eces.append(ece_c)
        cname = CLASS_NAMES[c] if c < len(CLASS_NAMES) else str(c)
        per_class_stats[cname] = {
            "ece_15": round(ece_c, 6),
            "aece_15": round(aece_c, 6),
            "brier": round(brier_c, 6),
            "mean_prob": round(float(np.mean(p_c)), 6),
            "empirical_freq": round(float(np.mean(y_c)), 6),
            "support": int(np.sum(labels == c)),
        }
    return float(np.mean(class_eces)), per_class_stats


def compute_reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> List[Dict[str, Any]]:
    """Return equal-width reliability diagram bin coordinates for plotting."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        mask = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        bins.append(
            {
                "bin_idx": i,
                "lo": round(lo, 6),
                "hi": round(hi, 6),
                "count": cnt,
                "avg_conf": round(float(np.mean(confidences[mask])), 6) if cnt > 0 else None,
                "avg_acc": round(float(np.mean(accuracies[mask])), 6) if cnt > 0 else None,
            }
        )
    return bins


def compute_full_calibration_profile(
    logits: np.ndarray,
    labels: np.ndarray,
    materials: np.ndarray,
    bin_counts: Tuple[int, ...] = (5, 10, 15, 20, 25),
) -> Dict[str, Any]:
    probs = softmax_np(logits)
    ece_by_bins = {f"ece_{m}": round(compute_ece(probs, labels, n_bins=m), 6) for m in bin_counts}
    aece_15 = round(compute_adaptive_ece(probs, labels, n_bins=15), 6)
    cw_ece, per_class = compute_classwise_ece(probs, labels, n_bins=15)

    mat_arr = np.asarray([str(m).strip().lower() for m in materials])
    by_material: Dict[str, Any] = {}
    for mtype in ("mono", "poly"):
        mask = mat_arr == mtype
        if int(np.sum(mask)) > 0:
            sub_logits = logits[mask]
            sub_probs = probs[mask]
            sub_labels = labels[mask]
            sub_cw_ece, _ = compute_classwise_ece(sub_probs, sub_labels, n_bins=15)
            by_material[mtype] = {
                "n_samples": int(np.sum(mask)),
                "ece_15": round(compute_ece(sub_probs, sub_labels, n_bins=15), 6),
                "aece_15": round(compute_adaptive_ece(sub_probs, sub_labels, n_bins=15), 6),
                "classwise_ece_15": round(sub_cw_ece, 6),
                "brier": round(compute_brier(sub_probs, sub_labels, num_classes=4), 6),
                "nll": round(compute_nll(sub_logits, sub_labels), 6),
                "reliability_bins_15": compute_reliability_bins(sub_probs, sub_labels, n_bins=15),
            }

    return {
        "ece_by_bins": ece_by_bins,
        "aece_15": aece_15,
        "classwise_ece_15": round(cw_ece, 6),
        "brier": round(compute_brier(probs, labels, num_classes=4), 6),
        "nll": round(compute_nll(logits, labels), 6),
        "per_class": per_class,
        "by_material": by_material,
        "reliability_bins_15": compute_reliability_bins(probs, labels, n_bins=15),
    }


# ---------------------------------------------------------------------------
# Loading Runs & Strict Out-of-Fold Calibration
# ---------------------------------------------------------------------------
def load_experiment_oof(run_dir: Path, num_folds: int = 5) -> Optional[Dict[str, Any]]:
    """Load all 5 folds of val_logits_fold{k}.npz and summary_fold{k}.json, aligned by sample index."""
    if not run_dir.exists():
        return None
    fold_records: List[Dict[str, Any]] = []
    for f in range(num_folds):
        npz_path = run_dir / f"val_logits_fold{f}.npz"
        if not npz_path.exists():
            return None
        d = np.load(npz_path, allow_pickle=True)
        summary_path = run_dir / f"summary_fold{f}.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        fold_records.append(
            {
                "fold": f,
                "logits": np.asarray(d["logits"], dtype=np.float64),
                "labels": np.asarray(d["labels"], dtype=np.int64),
                "materials": np.asarray([str(m).strip().lower() for m in d["materials"]]),
                "indices": np.asarray(d["indices"], dtype=np.int64),
                "summary": summary,
            }
        )

    # Strict nested OOF temperature scaling: for each fold f, fit T on the OTHER 4 folds,
    # then apply T to fold f (zero leakage into fold f).
    cal_logits_by_fold: List[np.ndarray] = []
    oof_temperatures: List[float] = []
    fold_metrics_uncal: List[Dict[str, Any]] = []
    fold_metrics_cal: List[Dict[str, Any]] = []

    for f in range(num_folds):
        other_logits = np.concatenate([fold_records[k]["logits"] for k in range(num_folds) if k != f], axis=0)
        other_labels = np.concatenate([fold_records[k]["labels"] for k in range(num_folds) if k != f], axis=0)
        ts = TemperatureScaler(init_temp=1.0)
        fit_info = ts.fit(other_logits, other_labels, max_iter=100)
        t_val = float(fit_info["temperature"])
        oof_temperatures.append(t_val)

        f_logits = fold_records[f]["logits"]
        f_cal_logits = f_logits / t_val
        cal_logits_by_fold.append(f_cal_logits)

        m_uncal = evaluate_predictions(
            f_logits, fold_records[f]["labels"], materials=fold_records[f]["materials"], n_bins=15
        )
        m_cal = evaluate_predictions(
            f_cal_logits, fold_records[f]["labels"], materials=fold_records[f]["materials"], n_bins=15
        )
        fold_metrics_uncal.append(m_uncal)
        fold_metrics_cal.append(m_cal)

    # Concatenate and sort by global sample index for exact cell-level pairing across models
    all_indices = np.concatenate([r["indices"] for r in fold_records], axis=0)
    sort_order = np.argsort(all_indices)

    logits_uncal = np.concatenate([r["logits"] for r in fold_records], axis=0)[sort_order]
    logits_cal = np.concatenate(cal_logits_by_fold, axis=0)[sort_order]
    labels = np.concatenate([r["labels"] for r in fold_records], axis=0)[sort_order]
    materials = np.concatenate([r["materials"] for r in fold_records], axis=0)[sort_order]
    indices = all_indices[sort_order]
    fold_ids = np.concatenate(
        [np.full(len(r["labels"]), r["fold"], dtype=np.int64) for r in fold_records], axis=0
    )[sort_order]

    param_stats = fold_records[0]["summary"].get("param_stats", {})

    return {
        "exp_name": run_dir.name,
        "indices": indices,
        "labels": labels,
        "materials": materials,
        "fold_ids": fold_ids,
        "logits_uncal": logits_uncal,
        "logits_cal": logits_cal,
        "oof_temperatures": [round(t, 6) for t in oof_temperatures],
        "mean_oof_temperature": round(float(np.mean(oof_temperatures)), 6),
        "param_stats": param_stats,
        "oof_uncal": evaluate_predictions(logits_uncal, labels, materials=materials, n_bins=15),
        "oof_cal": evaluate_predictions(logits_cal, labels, materials=materials, n_bins=15),
        "fold_metrics_uncal": fold_metrics_uncal,
        "fold_metrics_cal": fold_metrics_cal,
    }


# ---------------------------------------------------------------------------
# Fast Vectorized Paired Bootstrap & Significance Tests (Comment #9)
# ---------------------------------------------------------------------------
def _fast_macro_f1_and_bal_acc(labels: np.ndarray, preds: np.ndarray, num_classes: int = 4) -> Tuple[float, float, float]:
    """Fast exact Macro-F1, Balanced Accuracy, and Overall Accuracy via 1D bincount."""
    cm = np.bincount(labels * num_classes + preds, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_pos = cm.sum(axis=0).astype(np.float64)

    denom_f1 = 2.0 * tp + (pred_pos - tp) + (support - tp)
    f1s = np.where(denom_f1 > 0, (2.0 * tp) / np.maximum(denom_f1, 1.0), 0.0)
    recalls = np.where(support > 0, tp / np.maximum(support, 1.0), 0.0)
    acc = float(tp.sum() / max(cm.sum(), 1))
    return float(np.mean(f1s)), float(np.mean(recalls)), acc


def _fast_ece_from_prebinned(
    bin_ids: np.ndarray, confs: np.ndarray, accs: np.ndarray, idx: np.ndarray, n_bins: int = 15
) -> float:
    b = bin_ids[idx]
    c = confs[idx]
    a = accs[idx]
    counts = np.bincount(b, minlength=n_bins).astype(np.float64)
    sum_c = np.bincount(b, weights=c, minlength=n_bins)
    sum_a = np.bincount(b, weights=a, minlength=n_bins)
    return float(np.sum(np.abs(sum_a - sum_c)) / max(len(idx), 1))


def _precompute_model_arrays(exp: Dict[str, Any], n_bins: int = 15) -> Dict[str, np.ndarray]:
    labels = exp["labels"]
    probs_uncal = softmax_np(exp["logits_uncal"])
    probs_cal = softmax_np(exp["logits_cal"])
    preds = np.argmax(probs_cal, axis=1)

    one_hot = np.zeros_like(probs_cal)
    one_hot[np.arange(len(labels)), labels] = 1.0

    brier_i = np.sum((probs_cal - one_hot) ** 2, axis=1)
    nll_i = -np.log(np.clip(probs_cal[np.arange(len(labels)), labels], 1e-12, 1.0))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    def _bin_info(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        confs = np.max(probs, axis=1)
        accs = (np.argmax(probs, axis=1) == labels).astype(np.float64)
        # Match compute_ece boundary rule: bin 0 includes 0.0, bins >0 are (lo, hi]
        b_ids = np.searchsorted(bin_edges, confs, side="left") - 1
        b_ids = np.clip(b_ids, 0, n_bins - 1)
        return b_ids, confs, accs

    bu_id, bu_conf, bu_acc = _bin_info(probs_uncal)
    bc_id, bc_conf, bc_acc = _bin_info(probs_cal)

    return {
        "preds": preds,
        "brier_i": brier_i,
        "nll_i": nll_i,
        "bu_id": bu_id,
        "bu_conf": bu_conf,
        "bu_acc": bu_acc,
        "bc_id": bc_id,
        "bc_conf": bc_conf,
        "bc_acc": bc_acc,
    }


def paired_comparison(
    exp_a: Dict[str, Any],
    exp_b: Dict[str, Any],
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute fold-level paired tests, McNemar's test, and 10,000x paired stratified bootstrap CIs."""
    assert np.array_equal(exp_a["indices"], exp_b["indices"]), "Sample indices mismatch between models!"
    assert np.array_equal(exp_a["labels"], exp_b["labels"]), "Labels mismatch between models!"

    labels = exp_a["labels"]
    materials = exp_a["materials"]
    mono_mask = materials == "mono"
    poly_mask = materials == "poly"
    n = len(labels)

    # 1. Fold-level paired t-test & Wilcoxon signed-rank test (N=5 folds)
    fold_tests: Dict[str, Any] = {}
    fold_metric_specs = [
        ("macro_f1", "fold_metrics_cal", lambda m: m["macro_f1"]),
        ("balanced_acc", "fold_metrics_cal", lambda m: m["balanced_acc"]),
        ("overall_acc", "fold_metrics_cal", lambda m: m["overall_acc"]),
        ("ece_uncal", "fold_metrics_uncal", lambda m: m["ece"]),
        ("ece_cal", "fold_metrics_cal", lambda m: m["ece"]),
        ("brier_cal", "fold_metrics_cal", lambda m: m["brier"]),
        ("nll_cal", "fold_metrics_cal", lambda m: m["nll"]),
        (
            "mono_poly_gap",
            "fold_metrics_cal",
            lambda m: m["by_material"]["mono"]["macro_f1"] - m["by_material"]["poly"]["macro_f1"],
        ),
    ]
    for m_name, key, fn in fold_metric_specs:
        vals_a = np.array([fn(m) for m in exp_a[key]], dtype=np.float64)
        vals_b = np.array([fn(m) for m in exp_b[key]], dtype=np.float64)
        diffs = vals_a - vals_b
        if np.allclose(diffs, 0.0):
            t_stat, t_p = 0.0, 1.0
            w_stat, w_p = 0.0, 1.0
        else:
            t_res = stats.ttest_rel(vals_a, vals_b)
            t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
            try:
                w_res = stats.wilcoxon(vals_a, vals_b, zero_method="wilcox", alternative="two-sided")
                w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
            except ValueError:
                w_stat, w_p = 0.0, 1.0

        fold_tests[m_name] = {
            "a_mean": round(float(np.mean(vals_a)), 6),
            "a_std": round(float(np.std(vals_a, ddof=1)), 6),
            "b_mean": round(float(np.mean(vals_b)), 6),
            "b_std": round(float(np.std(vals_b, ddof=1)), 6),
            "mean_diff_a_minus_b": round(float(np.mean(diffs)), 6),
            "std_diff": round(float(np.std(diffs, ddof=1)), 6),
            "paired_t_stat": round(t_stat, 6) if not math.isnan(t_stat) else None,
            "paired_t_p": round(t_p, 6) if not math.isnan(t_p) else None,
            "wilcoxon_stat": round(w_stat, 6),
            "wilcoxon_p": round(w_p, 6),
        }

    # 2. McNemar's test on OOF Top-1 predictions (N=2,624)
    a_arr = _precompute_model_arrays(exp_a)
    b_arr = _precompute_model_arrays(exp_b)
    a_corr = a_arr["preds"] == labels
    b_corr = b_arr["preds"] == labels
    n01 = int(np.sum((~a_corr) & b_corr))  # A wrong, B right
    n10 = int(np.sum(a_corr & (~b_corr)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc > 0:
        mcnemar_exact_p = float(stats.binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided").pvalue)
        chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / n_disc if abs(n10 - n01) >= 1 else 0.0
        mcnemar_chi2_p = float(stats.chi2.sf(chi2_cc, df=1))
    else:
        mcnemar_exact_p, chi2_cc, mcnemar_chi2_p = 1.0, 0.0, 1.0

    mcnemar = {
        "n_samples": n,
        "a_right_b_wrong": n10,
        "a_wrong_b_right": n01,
        "exact_p": round(mcnemar_exact_p, 6),
        "chi2_cc": round(chi2_cc, 6),
        "chi2_p": round(mcnemar_chi2_p, 6),
    }

    # 3. 10,000x Paired Stratified Bootstrap (stratified by (label, material) joint stratum)
    rng = np.random.default_rng(seed)
    strata_indices: List[np.ndarray] = []
    for c in range(4):
        for mtype in ("mono", "poly"):
            s_idx = np.where((labels == c) & (materials == mtype))[0]
            if len(s_idx) > 0:
                strata_indices.append(s_idx)

    metric_names = [
        "macro_f1",
        "balanced_acc",
        "overall_acc",
        "ece_uncal",
        "ece_cal",
        "brier_cal",
        "nll_cal",
        "mono_poly_gap",
    ]
    boot_diffs = {k: np.empty(n_bootstrap, dtype=np.float64) for k in metric_names}

    # Point estimates on full OOF
    full_idx = np.arange(n)

    def _eval_subset(arr: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, float]:
        y_s = labels[idx]
        p_s = arr["preds"][idx]
        mf1, bacc, acc = _fast_macro_f1_and_bal_acc(y_s, p_s)
        m_mask = mono_mask[idx]
        p_mask = poly_mask[idx]
        mono_f1 = _fast_macro_f1_and_bal_acc(y_s[m_mask], p_s[m_mask])[0] if np.any(m_mask) else 0.0
        poly_f1 = _fast_macro_f1_and_bal_acc(y_s[p_mask], p_s[p_mask])[0] if np.any(p_mask) else 0.0
        return {
            "macro_f1": mf1,
            "balanced_acc": bacc,
            "overall_acc": acc,
            "ece_uncal": _fast_ece_from_prebinned(arr["bu_id"], arr["bu_conf"], arr["bu_acc"], idx),
            "ece_cal": _fast_ece_from_prebinned(arr["bc_id"], arr["bc_conf"], arr["bc_acc"], idx),
            "brier_cal": float(np.mean(arr["brier_i"][idx])),
            "nll_cal": float(np.mean(arr["nll_i"][idx])),
            "mono_poly_gap": mono_f1 - poly_f1,
        }

    point_a = _eval_subset(a_arr, full_idx)
    point_b = _eval_subset(b_arr, full_idx)

    for b in range(n_bootstrap):
        draw = np.concatenate([rng.choice(s_idx, size=len(s_idx), replace=True) for s_idx in strata_indices])
        ma = _eval_subset(a_arr, draw)
        mb = _eval_subset(b_arr, draw)
        for k in metric_names:
            boot_diffs[k][b] = ma[k] - mb[k]

    bootstrap_results: Dict[str, Any] = {}
    for k in metric_names:
        diffs = boot_diffs[k]
        lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
        p_pos = float(np.mean(diffs >= 0.0))
        p_neg = float(np.mean(diffs <= 0.0))
        p_two_sided = min(1.0, 2.0 * min(p_pos, p_neg))
        bootstrap_results[k] = {
            "a_oof": round(point_a[k], 6),
            "b_oof": round(point_b[k], 6),
            "diff_a_minus_b": round(point_a[k] - point_b[k], 6),
            "ci95_low": round(lo, 6),
            "ci95_high": round(hi, 6),
            "bootstrap_p_two_sided": round(p_two_sided, 6),
            "significant_at_005": bool((lo > 0.0) or (hi < 0.0)),
        }

    return {
        "model_a": exp_a["exp_name"],
        "model_b": exp_b["exp_name"],
        "n_bootstrap": n_bootstrap,
        "fold_level_tests": fold_tests,
        "mcnemar_test": mcnemar,
        "paired_bootstrap_oof": bootstrap_results,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run advisor-revision stats, multi-seed, and calibration analyses.")
    parser.add_argument("--runs-root", type=str, default="outputs/runs", help="Directory containing model run folders.")
    parser.add_argument(
        "--out-dir", type=str, default="outputs/advisor_revisions", help="Output directory for JSON/CSV summaries."
    )
    parser.add_argument("--n-bootstrap", type=int, default=10000, help="Number of paired stratified bootstrap draws.")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    args = parser.parse_args()

    runs_root = (REPO_ROOT / args.runs_root) if not Path(args.runs_root).is_absolute() else Path(args.runs_root)
    out_dir = (REPO_ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidate_exps = [
        "dinov2_lora_la_tau05",
        "dinov2_full_ft",
        "dinov2_noreg_lora_la_tau05",
        "dinov2_lora_la_tau05_seed100",
        "dinov2_lora_la_tau05_seed2026",
        "dinov2_full_ft_lr1e4",
        "elpv_lora_cal",
        "dinov2_lora_ce",
        "dinov2_linear_probe",
    ]
    loaded: Dict[str, Dict[str, Any]] = {}
    for name in candidate_exps:
        exp = load_experiment_oof(runs_root / name)
        if exp is not None:
            loaded[name] = exp
            print(
                f"[Loaded] {name}: OOF Macro-F1={exp['oof_cal']['macro_f1']:.4f}, "
                f"BalAcc={exp['oof_cal']['balanced_acc']:.4f}, "
                f"Cal-ECE={exp['oof_cal']['ece']:.4f} (T_oof={exp['mean_oof_temperature']:.3f})"
            )

    if not loaded:
        raise RuntimeError(f"No complete 5-fold runs found under {runs_root}!")

    # 1. Multi-seed summary (Comment #2)
    seed_exps = [
        ("seed_42", "dinov2_lora_la_tau05"),
        ("seed_100", "dinov2_lora_la_tau05_seed100"),
        ("seed_2026", "dinov2_lora_la_tau05_seed2026"),
    ]
    available_seeds = [(tag, loaded[name]) for tag, name in seed_exps if name in loaded]
    if available_seeds:
        seed_rows = []
        all_15_folds = []
        for tag, exp in available_seeds:
            m_u = exp["oof_uncal"]
            m_c = exp["oof_cal"]
            mono_f1 = m_c["by_material"]["mono"]["macro_f1"]
            poly_f1 = m_c["by_material"]["poly"]["macro_f1"]
            seed_rows.append(
                {
                    "seed_tag": tag,
                    "exp_name": exp["exp_name"],
                    "oof_macro_f1": m_c["macro_f1"],
                    "oof_balanced_acc": m_c["balanced_acc"],
                    "oof_overall_acc": m_c["overall_acc"],
                    "oof_mono_f1": mono_f1,
                    "oof_poly_f1": poly_f1,
                    "oof_mono_poly_gap": round(mono_f1 - poly_f1, 6),
                    "oof_ece_uncal": m_u["ece"],
                    "oof_ece_cal": m_c["ece"],
                    "oof_brier_cal": m_c["brier"],
                    "oof_nll_cal": m_c["nll"],
                    "mean_oof_temp": exp["mean_oof_temperature"],
                }
            )
            for fm_u, fm_c in zip(exp["fold_metrics_uncal"], exp["fold_metrics_cal"]):
                all_15_folds.append(
                    {
                        "macro_f1": fm_c["macro_f1"],
                        "balanced_acc": fm_c["balanced_acc"],
                        "overall_acc": fm_c["overall_acc"],
                        "mono_f1": fm_c["by_material"]["mono"]["macro_f1"],
                        "poly_f1": fm_c["by_material"]["poly"]["macro_f1"],
                        "mono_poly_gap": fm_c["by_material"]["mono"]["macro_f1"]
                        - fm_c["by_material"]["poly"]["macro_f1"],
                        "ece_uncal": fm_u["ece"],
                        "ece_cal": fm_c["ece"],
                        "brier_cal": fm_c["brier"],
                        "nll_cal": fm_c["nll"],
                    }
                )

        df_seeds = pd.DataFrame(seed_rows)
        df_15 = pd.DataFrame(all_15_folds)
        seed_level_agg = {
            col: {
                "mean": round(float(df_seeds[col].mean()), 6),
                "std": round(float(df_seeds[col].std(ddof=1)) if len(df_seeds) > 1 else 0.0, 6),
            }
            for col in df_seeds.columns
            if col not in ("seed_tag", "exp_name")
        }
        fold_15_agg = {
            col: {
                "mean": round(float(df_15[col].mean()), 6),
                "std": round(float(df_15[col].std(ddof=1)), 6),
            }
            for col in df_15.columns
        }
        multi_seed_out = {
            "n_seeds": len(available_seeds),
            "n_total_folds": len(all_15_folds),
            "per_seed_oof": seed_rows,
            "seed_level_mean_std": seed_level_agg,
            "across_all_folds_mean_std": fold_15_agg,
        }
        (out_dir / "multi_seed_summary.json").write_text(json.dumps(multi_seed_out, indent=2), encoding="utf-8")
        df_seeds.to_csv(out_dir / "multi_seed_summary.csv", index=False)
        print(f"[Saved] multi_seed_summary.json/csv ({len(available_seeds)} seeds, {len(all_15_folds)} folds)")

    # 2. Register ablation summary (Comment #8)
    reg_models = [m for m in ("dinov2_lora_la_tau05", "dinov2_noreg_lora_la_tau05") if m in loaded]
    if reg_models:
        reg_rows = []
        for m in reg_models:
            exp = loaded[m]
            m_u, m_c = exp["oof_uncal"], exp["oof_cal"]
            reg_rows.append(
                {
                    "exp_name": m,
                    "registers": 4 if "noreg" not in m else 0,
                    "trainable_params": exp["param_stats"].get("trainable_params"),
                    "total_params": exp["param_stats"].get("total_params"),
                    "trainable_pct": exp["param_stats"].get("trainable_pct"),
                    "macro_f1": m_c["macro_f1"],
                    "balanced_acc": m_c["balanced_acc"],
                    "overall_acc": m_c["overall_acc"],
                    "mono_f1": m_c["by_material"]["mono"]["macro_f1"],
                    "poly_f1": m_c["by_material"]["poly"]["macro_f1"],
                    "mono_poly_gap": round(
                        m_c["by_material"]["mono"]["macro_f1"] - m_c["by_material"]["poly"]["macro_f1"], 6
                    ),
                    "ece_uncal": m_u["ece"],
                    "ece_cal": m_c["ece"],
                    "brier_cal": m_c["brier"],
                    "nll_cal": m_c["nll"],
                    "f1_0.0": m_c["per_class_f1"]["0.0"],
                    "f1_0.33": m_c["per_class_f1"]["0.33"],
                    "f1_0.67": m_c["per_class_f1"]["0.67"],
                    "f1_1.0": m_c["per_class_f1"]["1.0"],
                }
            )
        (out_dir / "register_ablation_summary.json").write_text(json.dumps(reg_rows, indent=2), encoding="utf-8")
        pd.DataFrame(reg_rows).to_csv(out_dir / "register_ablation_summary.csv", index=False)
        print(f"[Saved] register_ablation_summary.json/csv ({len(reg_rows)} models)")

    # 3. Pairwise Statistical Significance & 10,000x Bootstrap CIs (Comment #9)
    pairs_to_test = [
        ("dinov2_lora_la_tau05", "dinov2_full_ft"),
        ("dinov2_lora_la_tau05", "dinov2_noreg_lora_la_tau05"),
        ("dinov2_lora_la_tau05", "dinov2_full_ft_lr1e4"),
        ("dinov2_lora_la_tau05", "elpv_lora_cal"),
        ("dinov2_full_ft_lr1e4", "dinov2_full_ft"),
    ]
    sig_results: Dict[str, Any] = {}
    sig_flat_rows: List[Dict[str, Any]] = []
    for ma, mb in pairs_to_test:
        if ma in loaded and mb in loaded:
            key = f"{ma}__vs__{mb}"
            print(f"[Stats] Running paired tests + {args.n_bootstrap}x bootstrap: {ma} vs {mb}...")
            res = paired_comparison(loaded[ma], loaded[mb], n_bootstrap=args.n_bootstrap, seed=args.seed)
            sig_results[key] = res
            for metric, b_info in res["paired_bootstrap_oof"].items():
                f_info = res["fold_level_tests"][metric]
                sig_flat_rows.append(
                    {
                        "pair": key,
                        "metric": metric,
                        "a_oof": b_info["a_oof"],
                        "b_oof": b_info["b_oof"],
                        "diff_a_minus_b": b_info["diff_a_minus_b"],
                        "ci95_low": b_info["ci95_low"],
                        "ci95_high": b_info["ci95_high"],
                        "boot_p": b_info["bootstrap_p_two_sided"],
                        "paired_t_p": f_info["paired_t_p"],
                        "wilcoxon_p": f_info["wilcoxon_p"],
                    }
                )
    if sig_results:
        (out_dir / "statistical_significance.json").write_text(json.dumps(sig_results, indent=2), encoding="utf-8")
        pd.DataFrame(sig_flat_rows).to_csv(out_dir / "statistical_significance.csv", index=False)
        print(f"[Saved] statistical_significance.json/csv ({len(sig_results)} pairs)")

    # 4. Calibration Granularity & Bin Sensitivity (Comment #6)
    cal_profiles: Dict[str, Any] = {}
    cal_flat_rows: List[Dict[str, Any]] = []
    for name, exp in loaded.items():
        prof_uncal = compute_full_calibration_profile(exp["logits_uncal"], exp["labels"], exp["materials"])
        prof_cal = compute_full_calibration_profile(exp["logits_cal"], exp["labels"], exp["materials"])
        cal_profiles[name] = {
            "mean_oof_temperature": exp["mean_oof_temperature"],
            "oof_temperatures": exp["oof_temperatures"],
            "uncalibrated": prof_uncal,
            "calibrated_oof": prof_cal,
        }
        for stage, prof in (("uncalibrated", prof_uncal), ("calibrated_oof", prof_cal)):
            row = {
                "exp_name": name,
                "stage": stage,
                **prof["ece_by_bins"],
                "aece_15": prof["aece_15"],
                "classwise_ece_15": prof["classwise_ece_15"],
                "brier": prof["brier"],
                "nll": prof["nll"],
                "mono_ece_15": prof["by_material"]["mono"]["ece_15"],
                "mono_aece_15": prof["by_material"]["mono"]["aece_15"],
                "poly_ece_15": prof["by_material"]["poly"]["ece_15"],
                "poly_aece_15": prof["by_material"]["poly"]["aece_15"],
            }
            for cname, cdict in prof["per_class"].items():
                row[f"ece_c_{cname}"] = cdict["ece_15"]
            cal_flat_rows.append(row)

    (out_dir / "calibration_granularity.json").write_text(json.dumps(cal_profiles, indent=2), encoding="utf-8")
    pd.DataFrame(cal_flat_rows).to_csv(out_dir / "calibration_granularity.csv", index=False)
    print(f"[Saved] calibration_granularity.json/csv ({len(cal_profiles)} models)")


if __name__ == "__main__":
    main()
