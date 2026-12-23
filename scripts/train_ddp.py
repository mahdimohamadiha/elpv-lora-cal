import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import TemperatureScaler
from src.dataset import ELPVDataset, build_transforms, load_elpv_raw
from src.engine import collect_val_logits, train_one_epoch
from src.losses import build_loss
from src.metrics import evaluate_predictions
from src.models import build_model
from src.seed import seed_everything, seed_worker


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base_config" in cfg:
        with open(cfg["base_config"], "r", encoding="utf-8") as bf:
            base_cfg = yaml.safe_load(bf)
        cfg = deep_merge(base_cfg, cfg)
    return cfg


def init_distributed() -> Dict[str, Any]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    if is_ddp:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            try:
                dist.init_process_group(backend="nccl", device_id=device)
            except TypeError:
                dist.init_process_group(backend="nccl")
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend="gloo")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    return {
        "is_ddp": is_ddp,
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "is_main": rank == 0,
        "device": device,
    }


def build_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int, min_lr: float, base_lr: float
) -> torch.optim.lr_scheduler.LambdaLR:
    min_ratio = min_lr / max(base_lr, 1e-12)

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        if epochs <= warmup_epochs:
            return 1.0
        progress = float(epoch - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def run_fold(
    fold: int,
    cfg: Dict[str, Any],
    splits_df: pd.DataFrame,
    images: np.ndarray,
    labels: np.ndarray,
    materials: np.ndarray,
    ddp_info: Dict[str, Any],
    out_dir: Path,
    epochs: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    is_main = ddp_info["is_main"]
    is_ddp = ddp_info["is_ddp"]
    device = ddp_info["device"]
    use_amp = device.type == "cuda" and str(cfg.get("amp_dtype", "float16")) == "float16"

    seed = int(cfg["seed"]) + fold
    seed_everything(seed, rank=ddp_info["rank"])

    train_idx = splits_df.loc[splits_df["fold"] != fold, "idx"].to_numpy(dtype=np.int64)
    val_idx = splits_df.loc[splits_df["fold"] == fold, "idx"].to_numpy(dtype=np.int64)
    train_class_counts = [int(np.sum(labels[train_idx] == c)) for c in range(int(cfg["num_classes"]))]

    img_size = int(cfg["img_size"])
    train_ds = ELPVDataset(images, labels, materials, train_idx, transform=build_transforms(img_size, True))
    val_ds = ELPVDataset(images, labels, materials, val_idx, transform=build_transforms(img_size, False))

    bs = int(cfg.get("training", {}).get("batch_size_per_gpu", cfg["batch_size_per_gpu"]))
    num_workers = int(cfg.get("num_workers", 2))

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=ddp_info["world_size"], rank=ddp_info["rank"], shuffle=True, seed=seed)
        if is_ddp
        else None
    )
    g = torch.Generator()
    g.manual_seed(seed + ddp_info["rank"])

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
    )
    # Exact rank-0 evaluation avoids DistributedSampler duplicate-padding artifacts in Macro-F1 and ECE
    val_loader = DataLoader(
        val_ds,
        batch_size=bs * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Build model directly from pre-cached weights (no asymmetric NCCL barriers)
    model, param_stats = build_model(cfg)
    model = model.to(device)
    if is_ddp:
        dist.barrier()
        model = DDP(
            model,
            device_ids=[ddp_info["local_rank"]] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )

    criterion = build_loss(cfg, train_class_counts).to(device)

    ocfg = cfg["optimizer"]
    base_lr = float(ocfg["lr"])
    min_lr = float(ocfg.get("min_lr", 1e-6))
    weight_decay = float(ocfg.get("weight_decay", cfg.get("weight_decay", 0.01)))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=base_lr, weight_decay=weight_decay)

    warmup_epochs = min(int(cfg.get("training", {}).get("warmup_epochs", cfg.get("warmup_epochs", 3))), max(epochs - 1, 0))
    scheduler = build_scheduler(optimizer, epochs=epochs, warmup_epochs=warmup_epochs, min_lr=min_lr, base_lr=base_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if is_main:
        print("=" * 72, flush=True)
        print(
            f"[{cfg['exp_name']}] Fold {fold} | Model={cfg['model']['name']} ({cfg['model']['adapt_mode']}) "
            f"| Loss={cfg['loss']['type']} (tau={cfg['loss'].get('tau', 0.0)})",
            flush=True,
        )
        print(
            f"Params: trainable={param_stats['trainable_params']:,} / total={param_stats['total_params']:,} "
            f"({param_stats['trainable_pct']:.2f}%) | Train={len(train_ds)} Val={len(val_ds)} | DDP={is_ddp} ({ddp_info['world_size']}x)",
            flush=True,
        )
        print("=" * 72, flush=True)

    best_macro_f1 = -1.0
    best_epoch = -1
    best_payload = None
    history: List[Dict[str, Any]] = []
    t_fold_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_clip=float(cfg.get("grad_clip", 1.0)),
        )
        scheduler.step()

        if is_main:
            raw_model = model.module if is_ddp else model
            val_logits, val_labels, val_mats, val_indices = collect_val_logits(
                model=raw_model,
                loader=val_loader,
                device=device,
                use_amp=use_amp,
            )
            val_metrics = evaluate_predictions(
                logits=val_logits,
                labels=val_labels,
                materials=val_mats,
                n_bins=int(cfg.get("ece_bins", 15)),
            )
            ep_sec = round(time.perf_counter() - t_ep, 2)
            lr_now = optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "lr": round(lr_now, 7),
                "train_loss": round(train_loss, 6),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_balanced_acc": val_metrics["balanced_acc"],
                "val_overall_acc": val_metrics["overall_acc"],
                "val_nll": val_metrics["nll"],
                "val_ece": val_metrics["ece"],
                "val_brier": val_metrics["brier"],
                "epoch_sec": ep_sec,
            }
            history.append(row)
            print(
                f"Epoch {epoch:02d}/{epochs:02d} ({ep_sec:5.2f}s) | "
                f"loss={train_loss:.4f} | macro_f1={val_metrics['macro_f1']:.4f} | "
                f"bal_acc={val_metrics['balanced_acc']:.4f} | acc={val_metrics['overall_acc']:.4f} | "
                f"ece={val_metrics['ece']:.4f} | brier={val_metrics['brier']:.4f}",
                flush=True,
            )

            if val_metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                best_payload = {
                    "logits": val_logits,
                    "labels": val_labels,
                    "materials": val_mats,
                    "indices": val_indices,
                    "metrics": val_metrics,
                }
                ckpt_path = out_dir / f"best_fold{fold}.pt"
                trainable_names = {n for n, p in raw_model.named_parameters() if p.requires_grad}
                trainable_state = {
                    k: v.detach().cpu()
                    for k, v in raw_model.state_dict().items()
                    if k in trainable_names
                }
                torch.save(
                    {
                        "fold": fold,
                        "epoch": epoch,
                        "best_macro_f1": best_macro_f1,
                        "config": cfg,
                        "param_stats": param_stats,
                        "trainable_state_dict": trainable_state,
                    },
                    ckpt_path,
                )

        if is_ddp:
            dist.barrier()

    summary: Dict[str, Any] = {}
    if is_main and best_payload is not None:
        elapsed = round(time.perf_counter() - t_fold_start, 2)
        logits_best = best_payload["logits"]
        labels_best = best_payload["labels"]
        mats_best = best_payload["materials"]
        indices_best = best_payload["indices"]

        np.savez_compressed(
            out_dir / f"val_logits_fold{fold}.npz",
            logits=logits_best.astype(np.float32),
            labels=labels_best.astype(np.int64),
            materials=mats_best,
            indices=indices_best.astype(np.int64),
            fold=np.int64(fold),
        )

        cal_cfg = cfg.get("calibration", {"enabled": True, "max_iter": 100})
        cal_fit = None
        cal_metrics = None
        if cal_cfg.get("enabled", True):
            ts = TemperatureScaler(init_temp=1.0)
            cal_fit = ts.fit(logits_best, labels_best, max_iter=int(cal_cfg.get("max_iter", 100)))
            cal_logits = ts.transform(logits_best)
            cal_metrics = evaluate_predictions(
                logits=cal_logits,
                labels=labels_best,
                materials=mats_best,
                n_bins=int(cfg.get("ece_bins", 15)),
            )
            assert cal_metrics["overall_acc"] == best_payload["metrics"]["overall_acc"], (
                "Temperature scaling altered Top-1 accuracy!"
            )

        summary = {
            "exp_name": cfg["exp_name"],
            "fold": fold,
            "seed": seed,
            "smoke_test": smoke_test,
            "epochs_run": epochs,
            "best_epoch": best_epoch,
            "elapsed_sec": elapsed,
            "world_size": ddp_info["world_size"],
            "train_class_counts": train_class_counts,
            "param_stats": param_stats,
            "uncalibrated": best_payload["metrics"],
            "calibration_fit": cal_fit,
            "calibrated": cal_metrics,
            "history": history,
        }
        summary_path = out_dir / f"summary_fold{fold}.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("-" * 72, flush=True)
        print(f"Fold {fold} Finished in {elapsed:.1f}s | Best Epoch={best_epoch}", flush=True)
        print(
            f"Uncalibrated -> Macro-F1={summary['uncalibrated']['macro_f1']:.4f} | "
            f"BalAcc={summary['uncalibrated']['balanced_acc']:.4f} | "
            f"ECE={summary['uncalibrated']['ece']:.4f} | Brier={summary['uncalibrated']['brier']:.4f}",
            flush=True,
        )
        if cal_metrics is not None and cal_fit is not None:
            print(
                f"Calibrated (T={cal_fit['temperature']:.4f}) -> "
                f"Macro-F1={cal_metrics['macro_f1']:.4f} | "
                f"ECE={cal_metrics['ece']:.4f} | Brier={cal_metrics['brier']:.4f} | "
                f"NLL: {cal_fit['nll_before']:.4f} -> {cal_fit['nll_after']:.4f}",
                flush=True,
            )
        print(f"Saved summary to: {summary_path}", flush=True)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DDP training script for ELPV-LoRA-Cal.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--fold", type=str, default="0", help="Fold index (0..4) or 'all'.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument("--smoke-test", action="store_true", help="Tag run as smoke test (separate output folder).")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional custom output directory.")
    args = parser.parse_args()

    ddp_info = init_distributed()
    try:
        cfg = load_config(args.config)
        epochs = int(args.epochs) if args.epochs is not None else int(cfg.get("training", {}).get("epochs", cfg["epochs"]))

        splits_path = Path(cfg["splits_csv"])
        if not splits_path.exists():
            raise FileNotFoundError(
                f"Splits CSV not found at {splits_path}. Run `python3 scripts/prepare_splits.py` first."
            )
        splits_df = pd.read_csv(splits_path)

        images, labels, materials = load_elpv_raw()

        run_name = f"{cfg['exp_name']}_smoke" if args.smoke_test else cfg["exp_name"]
        out_dir = Path(args.output_dir) if args.output_dir else Path(cfg["output_root"]) / run_name
        if ddp_info["is_main"]:
            out_dir.mkdir(parents=True, exist_ok=True)
        if ddp_info["is_ddp"]:
            dist.barrier()

        if args.fold.lower() == "all":
            folds = list(range(int(cfg["num_folds"])))
        else:
            folds = [int(args.fold)]

        for f in folds:
            run_fold(
                fold=f,
                cfg=cfg,
                splits_df=splits_df,
                images=images,
                labels=labels,
                materials=materials,
                ddp_info=ddp_info,
                out_dir=out_dir,
                epochs=epochs,
                smoke_test=args.smoke_test,
            )
    finally:
        if ddp_info["is_ddp"] and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
