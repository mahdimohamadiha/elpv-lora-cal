import argparse
import copy
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_exp_config(exp_key: str, base_cfg: Dict[str, Any], suite_cfg: Dict[str, Any]) -> Dict[str, Any]:
    if exp_key == "elpv_lora_cal":
        return yaml.safe_load((REPO_ROOT / "configs/elpv_lora_cal.yaml").read_text(encoding="utf-8"))

    spec = None
    for group in ("baselines", "ablations", "advisor_revisions"):
        if exp_key in suite_cfg.get(group, {}):
            spec = suite_cfg[group][exp_key]
            break
    if spec is None:
        raise ValueError(f"Unknown experiment key: {exp_key}")

    cfg: Dict[str, Any] = {
        "base_config": "configs/base.yaml",
        "exp_name": exp_key,
        "model": {
            "name": spec["model_name"],
            "pretrained": True,
            "dynamic_img_size": bool(spec.get("dynamic_img_size", False)),
            "adapt_mode": spec.get("adapt_mode", "full_ft"),
            "lora_r": int(spec.get("lora_r", 8)),
            "lora_alpha": int(spec.get("lora_alpha", 16)),
            "lora_dropout": float(spec.get("lora_dropout", 0.05)),
            "lora_target_modules": list(spec.get("lora_target_modules", ["qkv", "proj"])),
        },
        "loss": {
            "type": spec.get("loss_type", "ce"),
            "tau": float(spec.get("tau", 1.0 if spec.get("loss_type") == "logit_adjusted" else 0.0)),
        },
        "optimizer": {
            "lr": float(spec["lr"]),
            "min_lr": 1.0e-6,
            "weight_decay": float(spec.get("weight_decay", base_cfg.get("weight_decay", 0.01))),
        },
        "training": {
            "epochs": int(spec.get("epochs", base_cfg.get("epochs", 30))),
            "warmup_epochs": int(spec.get("warmup_epochs", base_cfg.get("warmup_epochs", 3))),
            "batch_size_per_gpu": int(spec.get("batch_size_per_gpu", base_cfg.get("batch_size_per_gpu", 32))),
        },
        "calibration": {
            "enabled": bool(spec.get("calibrate", True)),
            "max_iter": 100,
        },
    }
    if "seed" in spec:
        cfg["seed"] = int(spec["seed"])
    return cfg


def _fold_is_complete(out_dir: Path, fold: int, require_ckpt: bool = False) -> bool:
    has_logits = (out_dir / f"val_logits_fold{fold}.npz").exists()
    has_summary = (out_dir / f"summary_fold{fold}.json").exists()
    if not (has_logits and has_summary):
        return False
    if require_ckpt and not (out_dir / f"best_fold{fold}.pt").exists():
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a group or list of ELPV experiments via torchrun DDP.")
    parser.add_argument(
        "--suite",
        type=str,
        choices=["main", "baselines", "ablations", "advisor_revisions", "all"],
        default=None,
        help="Predefined experiment group to run.",
    )
    parser.add_argument("--exps", nargs="*", default=None, help="Specific experiment keys to run.")
    parser.add_argument("--fold", type=str, default="all", help="Fold index (0..4) or 'all'.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")
    parser.add_argument("--nproc", type=int, default=2, help="Number of GPUs for torchrun.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip folds that already have val_logits_fold{k}.npz and summary_fold{k}.json.",
    )
    parser.add_argument(
        "--require-ckpt",
        action="store_true",
        help="When --skip-existing is set, also require best_fold{k}.pt to exist before skipping.",
    )
    args = parser.parse_args()

    base_cfg = yaml.safe_load((REPO_ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    suite_cfg = yaml.safe_load((REPO_ROOT / "configs/baselines.yaml").read_text(encoding="utf-8"))

    exps: List[str] = []
    if args.exps:
        exps = list(args.exps)
    elif args.suite == "main":
        exps = ["elpv_lora_cal"]
    elif args.suite == "baselines":
        exps = list(suite_cfg["baselines"].keys())
    elif args.suite == "ablations":
        exps = list(suite_cfg["ablations"].keys())
    elif args.suite == "advisor_revisions":
        exps = list(suite_cfg["advisor_revisions"].keys())
    elif args.suite == "all":
        exps = (
            ["elpv_lora_cal"]
            + list(suite_cfg["baselines"].keys())
            + list(suite_cfg["ablations"].keys())
            + list(suite_cfg.get("advisor_revisions", {}).keys())
        )
    else:
        raise ValueError("Specify either --suite or --exps.")

    num_folds = int(base_cfg.get("num_folds", 5))
    requested_folds = list(range(num_folds)) if args.fold.lower() == "all" else [int(args.fold)]
    output_root = REPO_ROOT / str(base_cfg.get("output_root", "outputs/runs"))

    tmp_dir = Path(tempfile.mkdtemp(prefix="elpv_suite_cfgs_"))
    for exp_key in exps:
        cfg = build_exp_config(exp_key, base_cfg, suite_cfg)
        out_dir = output_root / cfg["exp_name"]

        if args.skip_existing:
            pending_folds = [
                f for f in requested_folds if not _fold_is_complete(out_dir, f, require_ckpt=args.require_ckpt)
            ]
            if not pending_folds:
                print(
                    f"\n>>> Skipping [{exp_key}]: all requested folds {requested_folds} already complete in {out_dir}.",
                    flush=True,
                )
                continue
        else:
            pending_folds = requested_folds

        cfg_path = tmp_dir / f"{exp_key}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        # Pre-cache weights once on single process so DDP ranks load locally
        print(f"\n>>> Pre-caching weights for [{exp_key}] ({cfg['model']['name']})...", flush=True)
        pre_code = (
            "import yaml; from src.models import build_model; "
            f"cfg=yaml.safe_load(open({str(cfg_path)!r})); cfg['num_classes']=4; "
            "_, st = build_model(cfg); print('Pre-cached OK:', st)"
        )
        subprocess.run([sys.executable, "-c", pre_code], cwd=str(REPO_ROOT), check=True)

        env = copy.deepcopy(dict(os.environ))
        env["OMP_NUM_THREADS"] = "2"
        env["HF_HUB_OFFLINE"] = "1"

        # If all folds are pending and --fold all was requested, launch one DDP command for all folds;
        # otherwise launch only the pending folds.
        fold_args = ["all"] if (args.fold.lower() == "all" and len(pending_folds) == num_folds) else [str(f) for f in pending_folds]
        for fold_arg in fold_args:
            cmd = [
                "torchrun",
                f"--nproc_per_node={args.nproc}",
                "scripts/train_ddp.py",
                "--config",
                str(cfg_path),
                "--fold",
                fold_arg,
            ]
            if args.epochs is not None:
                cmd.extend(["--epochs", str(args.epochs)])

            print(f">>> Launching DDP for [{exp_key}] (fold={fold_arg}): {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
