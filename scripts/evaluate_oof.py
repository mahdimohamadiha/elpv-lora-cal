import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import TemperatureScaler
from src.metrics import evaluate_predictions


def evaluate_run_dir(run_dir: Path, n_bins: int = 15) -> Dict[str, Any]:
    fold_files = sorted(run_dir.glob("val_logits_fold*.npz"))
    if not fold_files:
        raise FileNotFoundError(f"No val_logits_fold*.npz files found in {run_dir}")

    folds_data: List[Dict[str, Any]] = []
    param_stats = None
    total_elapsed = 0.0

    for fpath in fold_files:
        d = np.load(fpath, allow_pickle=True)
        fold_id = int(d["fold"])
        folds_data.append(
            {
                "fold": fold_id,
                "logits": d["logits"].astype(np.float32),
                "labels": d["labels"].astype(np.int64),
                "materials": d["materials"],
                "indices": d["indices"].astype(np.int64),
            }
        )
        spath = run_dir / f"summary_fold{fold_id}.json"
        if spath.exists():
            s = json.loads(spath.read_text(encoding="utf-8"))
            param_stats = s.get("param_stats", param_stats)
            total_elapsed += float(s.get("elapsed_sec", 0.0))

    folds_data.sort(key=lambda x: x["fold"])
    n_folds = len(folds_data)

    # 1. Per-fold uncalibrated metrics
    fold_uncal = []
    for fd in folds_data:
        fold_uncal.append(evaluate_predictions(fd["logits"], fd["labels"], fd["materials"], n_bins=n_bins))

    # 2. Strict Cross-Fitted Out-of-Fold Temperature Scaling (zero leakage: fit T on other folds, apply to held-out fold)
    oof_cal_logits_list = []
    fold_cal = []
    fold_temps = []
    for i, fd in enumerate(folds_data):
        if n_folds > 1:
            other_logits = np.concatenate([folds_data[j]["logits"] for j in range(n_folds) if j != i], axis=0)
            other_labels = np.concatenate([folds_data[j]["labels"] for j in range(n_folds) if j != i], axis=0)
            ts = TemperatureScaler(init_temp=1.0)
            ts.fit(other_logits, other_labels, max_iter=100)
            cal_logits = ts.transform(fd["logits"])
            fold_temps.append(ts.temperature)
        else:
            ts = TemperatureScaler(init_temp=1.0)
            ts.fit(fd["logits"], fd["labels"], max_iter=100)
            cal_logits = ts.transform(fd["logits"])
            fold_temps.append(ts.temperature)

        oof_cal_logits_list.append(cal_logits)
        fold_cal.append(evaluate_predictions(cal_logits, fd["labels"], fd["materials"], n_bins=n_bins))

    # 3. Pooled OOF metrics across all 2,624 samples
    all_raw_logits = np.concatenate([fd["logits"] for fd in folds_data], axis=0)
    all_cal_logits = np.concatenate(oof_cal_logits_list, axis=0)
    all_labels = np.concatenate([fd["labels"] for fd in folds_data], axis=0)
    all_materials = np.concatenate([fd["materials"] for fd in folds_data], axis=0)

    pooled_uncal = evaluate_predictions(all_raw_logits, all_labels, all_materials, n_bins=n_bins)
    pooled_cal = evaluate_predictions(all_cal_logits, all_labels, all_materials, n_bins=n_bins)

    def agg_mean_std(items: List[Dict[str, Any]], key: str) -> Dict[str, float]:
        vals = [float(x[key]) for x in items]
        return {"mean": round(float(np.mean(vals)), 6), "std": round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 6)}

    metrics_keys = ("macro_f1", "balanced_acc", "overall_acc", "nll", "ece", "brier")
    summary = {
        "run_name": run_dir.name,
        "n_folds": n_folds,
        "total_samples": int(len(all_labels)),
        "total_train_elapsed_sec": round(total_elapsed, 2),
        "param_stats": param_stats,
        "mean_temperature": round(float(np.mean(fold_temps)), 6),
        "std_temperature": round(float(np.std(fold_temps, ddof=1 if len(fold_temps) > 1 else 0)), 6),
        "fold_mean_std_uncal": {k: agg_mean_std(fold_uncal, k) for k in metrics_keys},
        "fold_mean_std_cal": {k: agg_mean_std(fold_cal, k) for k in metrics_keys},
        "pooled_oof_uncal": pooled_uncal,
        "pooled_oof_cal": pooled_cal,
    }
    (run_dir / "oof_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate 5-fold OOF logits with cross-fitted Temperature Scaling.")
    parser.add_argument("--runs-root", type=str, default="outputs/runs")
    parser.add_argument("--run", type=str, default=None, help="Optional single run folder name.")
    parser.add_argument("--out-csv", type=str, default="outputs/paper_assets/oof_comparison.csv")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    if args.run:
        run_dirs = [runs_root / args.run]
    else:
        run_dirs = sorted(
            d for d in runs_root.iterdir() if d.is_dir() and not d.name.endswith("_smoke") and list(d.glob("val_logits_fold*.npz"))
        )

    rows = []
    for rd in run_dirs:
        s = evaluate_run_dir(rd)
        p_u = s["pooled_oof_uncal"]
        p_c = s["pooled_oof_cal"]
        m_c = s["fold_mean_std_cal"]
        ps = s.get("param_stats") or {}
        rows.append(
            {
                "run": s["run_name"],
                "folds": s["n_folds"],
                "trainable_params": ps.get("trainable_params"),
                "trainable_pct": ps.get("trainable_pct"),
                "macro_f1_mean": m_c["macro_f1"]["mean"],
                "macro_f1_std": m_c["macro_f1"]["std"],
                "bal_acc_mean": m_c["balanced_acc"]["mean"],
                "acc_mean": m_c["overall_acc"]["mean"],
                "f1_0.0": p_c["per_class_f1"]["0.0"],
                "f1_0.33": p_c["per_class_f1"]["0.33"],
                "f1_0.67": p_c["per_class_f1"]["0.67"],
                "f1_1.0": p_c["per_class_f1"]["1.0"],
                "mono_macro_f1": p_c.get("by_material", {}).get("mono", {}).get("macro_f1"),
                "poly_macro_f1": p_c.get("by_material", {}).get("poly", {}).get("macro_f1"),
                "ece_uncal": p_u["ece"],
                "ece_cal": p_c["ece"],
                "brier_uncal": p_u["brier"],
                "brier_cal": p_c["brier"],
                "nll_uncal": p_u["nll"],
                "nll_cal": p_c["nll"],
                "mean_T": s["mean_temperature"],
                "train_sec": s["total_train_elapsed_sec"],
            }
        )
        print(
            f"[{s['run_name']}] Folds={s['n_folds']} | Macro-F1={m_c['macro_f1']['mean']:.4f}±{m_c['macro_f1']['std']:.4f} | "
            f"BalAcc={m_c['balanced_acc']['mean']:.4f} | Acc={m_c['overall_acc']['mean']:.4f} | "
            f"ECE: {p_u['ece']:.4f}->{p_c['ece']:.4f} | Brier: {p_u['brier']:.4f}->{p_c['brier']:.4f}"
        )

    if rows:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"\nSaved comparison CSV to: {out_csv}")


if __name__ == "__main__":
    main()
