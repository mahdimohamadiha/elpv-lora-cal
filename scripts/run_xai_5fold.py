#!/usr/bin/env python3
"""Full 5-Fold XAI Faithfulness Evaluation (N = 2,624 cells) for ELPV-LoRA-Cal.

Addresses Dr. Bahaghighat's Comment #1 by extending the 17-step RISE Deletion/Insertion
faithfulness evaluation from Fold 0 only (N = 525) to all 5 cross-validation folds
(N = 2,624), reporting both 5-fold mean +/- SD and pooled full-dataset metrics overall,
by wafer material (Mono-Si vs. Poly-Si), and by defect severity grade (0.0, 0.33, 0.67, 1.0).

Reuses the exact attribution & perturbation protocol from ``scripts/run_xai_eval.py``.

Outputs saved to ``outputs/advisor_revisions/``:
  - xai_5fold_summary.json
  - xai_5fold_curves.json
  - xai_5fold_summary.csv
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_suite import build_exp_config
from scripts.run_xai_eval import (
    compute_attributions_batch,
    evaluate_perturbation_curves,
    load_trained_model,
    summarize_curves,
)
from src.dataset import ELPVDataset, build_transforms, load_elpv_raw
from src.seed import seed_everything


def _load_fold_temperature(run_dir: Path, fold: int) -> float:
    summary_path = run_dir / f"summary_fold{fold}.json"
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        cal_fit = s.get("calibration_fit") or {}
        if "temperature" in cal_fit and cal_fit["temperature"] is not None:
            return float(cal_fit["temperature"])
    return 1.0


def evaluate_model_5fold(
    exp_key: str,
    runs_root: Path,
    splits_df: pd.DataFrame,
    images: np.ndarray,
    labels: np.ndarray,
    materials: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    n_steps: int = 16,
    methods: Sequence[str] = ("cls_attn", "grad_patch", "grad_attn", "random"),
) -> Dict[str, Any]:
    base_cfg = yaml.safe_load((REPO_ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    suite_cfg = yaml.safe_load((REPO_ROOT / "configs/baselines.yaml").read_text(encoding="utf-8"))
    cfg_dict = build_exp_config(exp_key, base_cfg, suite_cfg)

    tmp_cfg = Path(tempfile.mkdtemp(prefix=f"xai5f_{exp_key}_")) / f"{exp_key}.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    run_dir = runs_root / exp_key
    val_tf = build_transforms(img_size=int(base_cfg.get("img_size", 224)), is_train=False)

    per_fold_summaries: List[Dict[str, Any]] = []
    pooled_del: Dict[str, List[np.ndarray]] = {m: [] for m in methods}
    pooled_ins: Dict[str, List[np.ndarray]] = {m: [] for m in methods}
    pooled_mats: List[np.ndarray] = []
    pooled_labels: List[np.ndarray] = []
    fracs_ref = None

    t0 = time.perf_counter()
    for fold in range(int(base_cfg.get("num_folds", 5))):
        ckpt_path = run_dir / f"best_fold{fold}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint for {exp_key} fold {fold}: {ckpt_path}")

        temp = _load_fold_temperature(run_dir, fold)
        print(f"\n>>> [{exp_key}] Fold {fold} | ckpt={ckpt_path.name} | T={temp:.4f}", flush=True)
        model, _ = load_trained_model(str(tmp_cfg), str(ckpt_path), device)

        idx_col = "idx" if "idx" in splits_df.columns else "index"
        val_idx = splits_df.loc[splits_df["fold"] == fold, idx_col].to_numpy(dtype=np.int64)
        ds = ELPVDataset(images=images, labels=labels, materials=materials, indices=val_idx, transform=val_tf)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

        all_imgs: List[torch.Tensor] = []
        all_labels: List[np.ndarray] = []
        all_mats: List[str] = []
        all_preds: List[np.ndarray] = []
        maps_by_method: Dict[str, List[np.ndarray]] = {"cls_attn": [], "grad_patch": [], "grad_attn": []}

        for batch in loader:
            xb = batch["image"].to(device)
            yb = batch["label"].numpy()
            with torch.no_grad():
                logits_pred = model(xb)
                preds = logits_pred.argmax(dim=-1)

            attr = compute_attributions_batch(model, xb, preds)
            all_imgs.append(batch["image"].cpu())
            all_labels.append(yb)
            all_mats.extend(list(batch["material"]))
            all_preds.append(preds.cpu().numpy())
            maps_by_method["cls_attn"].append(attr["cls_attn"])
            maps_by_method["grad_patch"].append(attr["grad_patch"])
            maps_by_method["grad_attn"].append(attr["grad_attn"])

        imgs_tensor = torch.cat(all_imgs, dim=0)
        fold_labels = np.concatenate(all_labels, axis=0)
        fold_mats = np.asarray([str(m).strip().lower() for m in all_mats])
        fold_preds = np.concatenate(all_preds, axis=0)

        rng = np.random.default_rng(42 + fold)
        grid = maps_by_method["cls_attn"][0].shape[1]
        method_maps: Dict[str, np.ndarray] = {
            "cls_attn": np.concatenate(maps_by_method["cls_attn"], axis=0),
            "grad_patch": np.concatenate(maps_by_method["grad_patch"], axis=0),
            "grad_attn": np.concatenate(maps_by_method["grad_attn"], axis=0),
            "random": rng.random((len(fold_labels), grid, grid), dtype=np.float32),
        }

        fold_summary: Dict[str, Any] = {"fold": fold, "n_samples": int(len(fold_labels)), "temperature": round(temp, 6), "methods": {}}
        for m in methods:
            res = evaluate_perturbation_curves(
                model=model,
                images_np=imgs_tensor,
                patch_maps=method_maps[m],
                target_classes=fold_preds,
                temperature=temp,
                device=device,
                batch_size=batch_size,
                n_steps=n_steps,
            )
            fracs_ref = res["fracs"]
            pooled_del[m].append(res["deletion"])
            pooled_ins[m].append(res["insertion"])
            s = summarize_curves(res["deletion"], res["insertion"], res["fracs"], fold_mats, fold_labels)
            fold_summary["methods"][m] = s
            ov = s["overall"]
            print(
                f"    {m:10s} | Del={ov['deletion_auc']:.4f} | Ins={ov['insertion_auc']:.4f} | "
                f"Margin={ov['faithfulness_margin']:+.4f} | Drop@20%={ov['drop_at_19pct']:.4f}",
                flush=True,
            )

        pooled_mats.append(fold_mats)
        pooled_labels.append(fold_labels)
        per_fold_summaries.append(fold_summary)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate pooled (N=2,624) and 5-fold mean +/- SD
    all_mats_np = np.concatenate(pooled_mats, axis=0)
    all_labels_np = np.concatenate(pooled_labels, axis=0)

    pooled_summary: Dict[str, Any] = {}
    fold_mean_std: Dict[str, Any] = {}
    curves_out: Dict[str, Any] = {"fracs": [round(float(x), 6) for x in fracs_ref], "methods": {}}

    for m in methods:
        del_all = np.concatenate(pooled_del[m], axis=0)
        ins_all = np.concatenate(pooled_ins[m], axis=0)
        pooled_summary[m] = summarize_curves(del_all, ins_all, fracs_ref, all_mats_np, all_labels_np)

        # 5-fold mean +/- SD across fold-level overall metrics
        fold_dels = [fs["methods"][m]["overall"]["deletion_auc"] for fs in per_fold_summaries]
        fold_inss = [fs["methods"][m]["overall"]["insertion_auc"] for fs in per_fold_summaries]
        fold_margs = [fs["methods"][m]["overall"]["faithfulness_margin"] for fs in per_fold_summaries]
        fold_d20s = [fs["methods"][m]["overall"]["drop_at_19pct"] for fs in per_fold_summaries]
        fold_mean_std[m] = {
            "del_auc_mean": round(float(np.mean(fold_dels)), 6),
            "del_auc_std": round(float(np.std(fold_dels, ddof=1)), 6),
            "ins_auc_mean": round(float(np.mean(fold_inss)), 6),
            "ins_auc_std": round(float(np.std(fold_inss, ddof=1)), 6),
            "margin_mean": round(float(np.mean(fold_margs)), 6),
            "margin_std": round(float(np.std(fold_margs, ddof=1)), 6),
            "drop20_mean": round(float(np.mean(fold_d20s)), 6),
            "drop20_std": round(float(np.std(fold_d20s, ddof=1)), 6),
        }

        curves_out["methods"][m] = {
            "deletion_mean": [round(float(x), 6) for x in np.mean(del_all, axis=0)],
            "deletion_std": [round(float(x), 6) for x in np.std(del_all, axis=0)],
            "insertion_mean": [round(float(x), 6) for x in np.mean(ins_all, axis=0)],
            "insertion_std": [round(float(x), 6) for x in np.std(ins_all, axis=0)],
        }

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "exp_name": exp_key,
        "n_total_samples": int(len(all_labels_np)),
        "elapsed_sec": elapsed,
        "fold_mean_std": fold_mean_std,
        "pooled_summary": pooled_summary,
        "per_fold": per_fold_summaries,
        "curves": curves_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 5-fold XAI faithfulness evaluation (N=2,624).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["dinov2_lora_la_tau05"],
        help="Experiment keys to evaluate across all 5 folds.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["cls_attn", "grad_patch", "grad_attn", "random"],
        help="Attribution methods to evaluate.",
    )
    parser.add_argument("--runs-root", type=str, default="outputs/runs", help="Directory with trained checkpoints.")
    parser.add_argument(
        "--out-dir", type=str, default="outputs/advisor_revisions", help="Output directory for 5-fold XAI JSON/CSV."
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-steps", type=int, default=16)
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    runs_root = (REPO_ROOT / args.runs_root) if not Path(args.runs_root).is_absolute() else Path(args.runs_root)
    out_dir = (REPO_ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_df = pd.read_csv(REPO_ROOT / "outputs/splits/elpv_5fold.csv")
    images, labels, materials = load_elpv_raw()

    all_summaries: Dict[str, Any] = {}
    all_curves: Dict[str, Any] = {}
    flat_rows: List[Dict[str, Any]] = []

    for exp_key in args.models:
        res = evaluate_model_5fold(
            exp_key=exp_key,
            runs_root=runs_root,
            splits_df=splits_df,
            images=images,
            labels=labels,
            materials=materials,
            device=device,
            batch_size=args.batch_size,
            n_steps=args.n_steps,
            methods=tuple(args.methods),
        )
        all_curves[exp_key] = res.pop("curves")
        all_summaries[exp_key] = res

        for m in args.methods:
            ms = res["fold_mean_std"][m]
            ps = res["pooled_summary"][m]
            flat_rows.append(
                {
                    "exp_name": exp_key,
                    "method": m,
                    "n_samples": res["n_total_samples"],
                    "del_auc_5f_mean": ms["del_auc_mean"],
                    "del_auc_5f_std": ms["del_auc_std"],
                    "ins_auc_5f_mean": ms["ins_auc_mean"],
                    "ins_auc_5f_std": ms["ins_auc_std"],
                    "margin_5f_mean": ms["margin_mean"],
                    "margin_5f_std": ms["margin_std"],
                    "drop20_5f_mean": ms["drop20_mean"],
                    "drop20_5f_std": ms["drop20_std"],
                    "pooled_del_auc": ps["overall"]["deletion_auc"],
                    "pooled_ins_auc": ps["overall"]["insertion_auc"],
                    "pooled_margin": ps["overall"]["faithfulness_margin"],
                    "mono_margin": ps["by_material"]["mono"]["faithfulness_margin"],
                    "poly_margin": ps["by_material"]["poly"]["faithfulness_margin"],
                }
            )

    (out_dir / "xai_5fold_summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    (out_dir / "xai_5fold_curves.json").write_text(json.dumps(all_curves, indent=2), encoding="utf-8")
    pd.DataFrame(flat_rows).to_csv(out_dir / "xai_5fold_summary.csv", index=False)
    print(f"\n[Done] Saved 5-fold XAI summaries to {out_dir}")


if __name__ == "__main__":
    main()
