#!/usr/bin/env python3
"""Transformer XAI Attribution & Quantitative Faithfulness Evaluation for ELPV-LoRA-Cal.

Evaluates Fold-0 checkpoints of:
  1. ELPV-LoRA-Cal (dinov2_lora_la_tau05, tau=0.5, 1.03% trainable)
  2. DINOv2 Full FT (dinov2_full_ft, 100% trainable)

Computes:
  - Qualitative attribution maps (Grad-Patch, CLS-Attention, Grad-Attention)
    for showcase Mono-Si/Poly-Si cells across all 4 severity grades plus
    LoRA-vs-FullFT disagreement and borderline confidence cases.
  - Quantitative Deletion AUC & Insertion AUC (17-step patch perturbation,
    Petsiuk et al. RISE protocol) across all 525 Fold-0 validation cells,
    stratified by wafer material (Mono-Si vs Poly-Si) and defect grade.

Outputs saved to ``outputs/xai/``:
  - xai_faithfulness_summary.json
  - xai_curves.json
  - qualitative_samples.npz
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import ELPVDataset, build_transforms, load_elpv_raw
from src.models import build_model
from src.seed import seed_everything


def unwrap_vit(model: nn.Module) -> nn.Module:
    """Return the underlying timm VisionTransformer from a PEFT or plain model."""
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_trained_model(cfg_path: str, ckpt_path: str, device: torch.device) -> Tuple[nn.Module, dict]:
    with open(cfg_path, "r") as f:
        raw_cfg = yaml.safe_load(f)
    if "base_config" in raw_cfg:
        with open(raw_cfg["base_config"], "r") as bf:
            base_cfg = yaml.safe_load(bf)
        cfg = _deep_merge(base_cfg, raw_cfg)
    else:
        cfg = raw_cfg
    model, _ = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("trainable_state_dict", ckpt.get("state_dict", ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Verify all trainable weights loaded cleanly
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    missing_trainable = [k for k in missing if k in trainable_keys]
    if missing_trainable:
        raise RuntimeError(f"Missing trainable keys when loading {ckpt_path}: {missing_trainable[:5]}")
    model.to(device)
    model.eval()
    return model, cfg


def compute_attributions_batch(
    model: nn.Module,
    images: torch.Tensor,
    target_classes: torch.Tensor,
) -> Dict[str, np.ndarray]:
    """Compute 16x16 patch attribution maps for a batch: grad_patch, cls_attn, grad_attn."""
    vit = unwrap_vit(model)
    last_block = vit.blocks[-1]
    prefix = int(getattr(vit, "num_prefix_tokens", 5))
    num_heads = int(last_block.attn.num_heads)
    head_dim = int(last_block.attn.head_dim)
    scale = float(getattr(last_block.attn, "scale", head_dim ** -0.5))

    cache: Dict[str, torch.Tensor] = {}

    def hook_block_out(_mod, _inp, out):
        out.retain_grad()
        cache["block_out"] = out

    def hook_qkv(_mod, _inp, out):
        cache["qkv"] = out.detach()

    h1 = last_block.register_forward_hook(hook_block_out)
    h2 = last_block.attn.qkv.register_forward_hook(hook_qkv)

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(images)
            selected = logits.gather(1, target_classes.view(-1, 1)).sum()
            selected.backward()

        block_out = cache["block_out"]  # [B, N, D]
        block_grad = block_out.grad     # [B, N, D]
        if block_grad is None:
            raise RuntimeError("No gradient captured on last transformer block output.")

        B, N, _ = block_out.shape
        n_patches = N - prefix
        grid = int(round(math.sqrt(n_patches)))
        assert grid * grid == n_patches, f"Expected square patch grid, got {n_patches}"

        # 1. Grad-Patch (ViT-GradCAM over spatial tokens)
        act_spatial = block_out[:, prefix:, :].detach()
        grad_spatial = block_grad[:, prefix:, :].detach()
        grad_patch = F.relu((act_spatial * grad_spatial).sum(dim=-1))  # [B, P]

        # 2. CLS-to-Patch Self-Attention on final block
        qkv = cache["qkv"].reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        if hasattr(last_block.attn, "q_norm") and last_block.attn.q_norm is not None:
            q = last_block.attn.q_norm(q)
        if hasattr(last_block.attn, "k_norm") and last_block.attn.k_norm is not None:
            k = last_block.attn.k_norm(k)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1).mean(dim=1)  # [B, N, N]
        cls_attn = attn[:, 0, prefix:]           # [B, P]

        # Normalize both to [0, 1] per sample
        def norm01(t: torch.Tensor) -> torch.Tensor:
            t_min = t.amin(dim=-1, keepdim=True)
            t_max = t.amax(dim=-1, keepdim=True)
            return (t - t_min) / (t_max - t_min + 1e-8)

        gp_n = norm01(grad_patch)
        ca_n = norm01(cls_attn)
        ga_n = norm01(gp_n * ca_n)

        return {
            "logits": logits.detach().cpu().numpy(),
            "grad_patch": gp_n.reshape(B, grid, grid).cpu().numpy(),
            "cls_attn": ca_n.reshape(B, grid, grid).cpu().numpy(),
            "grad_attn": ga_n.reshape(B, grid, grid).cpu().numpy(),
        }
    finally:
        h1.remove()
        h2.remove()


@torch.no_grad()
def evaluate_perturbation_curves(
    model: nn.Module,
    images_np: torch.Tensor,
    patch_maps: np.ndarray,
    target_classes: np.ndarray,
    temperature: float,
    device: torch.device,
    batch_size: int = 32,
    n_steps: int = 16,
) -> Dict[str, np.ndarray]:
    """Compute 17-step (0..100%) Deletion & Insertion probability curves over all samples."""
    N, C, H, W = images_np.shape
    grid = patch_maps.shape[1]
    patch_size = H // grid
    assert patch_size * grid == H, f"H={H} not divisible by grid={grid}"

    flat_scores = patch_maps.reshape(N, -1)
    order = np.argsort(-flat_scores, axis=1)  # descending importance [N, P]
    n_patches = flat_scores.shape[1]
    fracs = np.linspace(0.0, 1.0, n_steps + 1)

    del_probs = np.zeros((N, n_steps + 1), dtype=np.float32)
    ins_probs = np.zeros((N, n_steps + 1), dtype=np.float32)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        xb = images_np[start:end].to(device)
        yb = torch.tensor(target_classes[start:end], dtype=torch.long, device=device)
        ord_b = order[start:end]
        bsz = end - start

        for step_idx, frac in enumerate(fracs):
            k = int(round(frac * n_patches))
            mask = torch.zeros((bsz, n_patches), dtype=torch.float32, device=device)
            if k > 0:
                idx_t = torch.tensor(ord_b[:, :k], dtype=torch.long, device=device)
                mask.scatter_(1, idx_t, 1.0)
            mask_2d = mask.reshape(bsz, 1, grid, grid)
            mask_px = F.interpolate(mask_2d, size=(H, W), mode="nearest")

            # Deletion: mask out top-k patches with 0.0 (ImageNet mean gray)
            x_del = xb * (1.0 - mask_px)
            # Insertion: reveal only top-k patches from 0.0 baseline
            x_ins = xb * mask_px

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits_del = model(x_del).float() / temperature
                logits_ins = model(x_ins).float() / temperature

            p_del = F.softmax(logits_del, dim=-1).gather(1, yb.view(-1, 1)).squeeze(1)
            p_ins = F.softmax(logits_ins, dim=-1).gather(1, yb.view(-1, 1)).squeeze(1)

            del_probs[start:end, step_idx] = p_del.cpu().numpy()
            ins_probs[start:end, step_idx] = p_ins.cpu().numpy()

    return {"fracs": fracs, "deletion": del_probs, "insertion": ins_probs}


def summarize_curves(
    del_probs: np.ndarray,
    ins_probs: np.ndarray,
    fracs: np.ndarray,
    materials: np.ndarray,
    labels: np.ndarray,
) -> dict:
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    del_auc = _trapz(del_probs, fracs, axis=1)
    ins_auc = _trapz(ins_probs, fracs, axis=1)
    margin = ins_auc - del_auc

    # Index closest to 20% perturbation (3/16 = 18.75%)
    idx20 = int(np.argmin(np.abs(fracs - 0.20)))
    drop20 = del_probs[:, 0] - del_probs[:, idx20]
    gain20 = ins_probs[:, idx20] - ins_probs[:, 0]

    def agg(mask):
        return {
            "n": int(mask.sum()),
            "deletion_auc": round(float(del_auc[mask].mean()), 4),
            "insertion_auc": round(float(ins_auc[mask].mean()), 4),
            "faithfulness_margin": round(float(margin[mask].mean()), 4),
            "drop_at_19pct": round(float(drop20[mask].mean()), 4),
            "gain_at_19pct": round(float(gain20[mask].mean()), 4),
        }

    all_mask = np.ones(len(labels), dtype=bool)
    out = {
        "overall": agg(all_mask),
        "by_material": {
            m: agg(materials == m) for m in ("mono", "poly")
        },
        "by_class": {
            str(c): agg(labels == c) for c in range(4)
        },
    }
    return out


def upsample_map(m16: np.ndarray, size: int = 224) -> np.ndarray:
    t = torch.tensor(m16, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(size, size), mode="bicubic", align_corners=False).squeeze().numpy()
    up = np.clip(up, 0.0, None)
    if up.max() > 1e-8:
        up = (up - up.min()) / (up.max() - up.min() + 1e-8)
    return up.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Run Transformer XAI attribution & faithfulness evaluation on ELPV Fold 0.")
    parser.add_argument("--splits-csv", default="outputs/splits/elpv_5fold.csv")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--lora-cfg", default="configs/dinov2_lora_la_tau05.yaml")
    parser.add_argument("--lora-ckpt", default="outputs/runs/dinov2_lora_la_tau05/best_fold0.pt")
    parser.add_argument("--lora-temp", type=float, default=1.4362)
    parser.add_argument("--fullft-cfg", default="configs/dinov2_full_ft.yaml")
    parser.add_argument("--fullft-ckpt", default="outputs/runs/dinov2_full_ft/best_fold0.pt")
    parser.add_argument("--fullft-temp", type=float, default=1.6170)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-dir", default="outputs/xai")
    args = parser.parse_args()

    t0 = time.time()
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[XAI] Running on device={device}, fold={args.fold}", flush=True)

    # Load ELPV Fold-0 validation set
    images_raw, labels_all, materials_all = load_elpv_raw()
    splits_df = pd.read_csv(args.splits_csv)
    idx_col = "idx" if "idx" in splits_df.columns else "index"
    val_indices = splits_df.loc[splits_df["fold"] == args.fold, idx_col].to_numpy(dtype=np.int64)

    val_ds = ELPVDataset(
        images=images_raw,
        labels=labels_all,
        materials=materials_all,
        indices=val_indices,
        transform=build_transforms(224, is_train=False),
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Preload normalized tensors for fast perturbation loops
    all_imgs, all_labels, all_mats, all_idxs = [], [], [], []
    for batch in val_loader:
        all_imgs.append(batch["image"])
        all_labels.append(batch["label"].numpy())
        all_mats.extend(batch["material"])
        all_idxs.append(batch["index"].numpy())

    val_tensors = torch.cat(all_imgs, dim=0)  # [525, 3, 224, 224]
    val_labels = np.concatenate(all_labels)
    val_mats = np.asarray(all_mats)
    val_idxs = np.concatenate(all_idxs)
    N = len(val_labels)
    print(f"[XAI] Loaded {N} Fold-{args.fold} validation cells.", flush=True)

    models_spec = [
        ("elpv_lora_cal_tau05", args.lora_cfg, args.lora_ckpt, args.lora_temp),
        ("dinov2_full_ft", args.fullft_cfg, args.fullft_ckpt, args.fullft_temp),
    ]

    summary = {"fold": args.fold, "n_samples": int(N), "models": {}}
    curves_export = {}
    per_model_cache = {}

    rng = np.random.default_rng(42)
    rand_maps = rng.random((N, 16, 16), dtype=np.float32)

    for mname, cfg_p, ckpt_p, temp in models_spec:
        print(f"\n[XAI] Evaluating {mname} (T={temp:.4f})...", flush=True)
        model, _ = load_trained_model(cfg_p, ckpt_p, device)

        # First pass: collect logits & attributions for predicted class
        logits_list, gp_list, ca_list, ga_list = [], [], [], []
        for s in range(0, N, args.batch_size):
            e = min(s + args.batch_size, N)
            xb = val_tensors[s:e].to(device)
            with torch.no_grad():
                pred_c = model(xb).argmax(dim=1)
            res = compute_attributions_batch(model, xb, pred_c)
            logits_list.append(res["logits"])
            gp_list.append(res["grad_patch"])
            ca_list.append(res["cls_attn"])
            ga_list.append(res["grad_attn"])

        logits_np = np.concatenate(logits_list, axis=0)
        preds_np = logits_np.argmax(axis=1)
        probs_cal = F.softmax(torch.tensor(logits_np, dtype=torch.float32) / temp, dim=-1).numpy()
        maps_dict = {
            "grad_patch": np.concatenate(gp_list, axis=0),
            "cls_attn": np.concatenate(ca_list, axis=0),
            "grad_attn": np.concatenate(ga_list, axis=0),
            "random": rand_maps,
        }

        per_model_cache[mname] = {
            "preds": preds_np,
            "probs_cal": probs_cal,
            "maps": maps_dict,
        }

        summary["models"][mname] = {"temperature": temp, "methods": {}}
        curves_export[mname] = {}

        for method_name, pmaps in maps_dict.items():
            t_m = time.time()
            res_c = evaluate_perturbation_curves(
                model=model,
                images_np=val_tensors,
                patch_maps=pmaps,
                target_classes=preds_np,
                temperature=temp,
                device=device,
                batch_size=args.batch_size,
                n_steps=16,
            )
            stats = summarize_curves(
                res_c["deletion"], res_c["insertion"], res_c["fracs"], val_mats, val_labels
            )
            summary["models"][mname]["methods"][method_name] = stats
            curves_export[mname][method_name] = {
                "fracs": res_c["fracs"].tolist(),
                "deletion_mean": res_c["deletion"].mean(axis=0).tolist(),
                "insertion_mean": res_c["insertion"].mean(axis=0).tolist(),
                "deletion_mono": res_c["deletion"][val_mats == "mono"].mean(axis=0).tolist(),
                "deletion_poly": res_c["deletion"][val_mats == "poly"].mean(axis=0).tolist(),
                "insertion_mono": res_c["insertion"][val_mats == "mono"].mean(axis=0).tolist(),
                "insertion_poly": res_c["insertion"][val_mats == "poly"].mean(axis=0).tolist(),
            }
            ov = stats["overall"]
            print(
                f"  {method_name:10s} | Del AUC={ov['deletion_auc']:.4f} | Ins AUC={ov['insertion_auc']:.4f} "
                f"| Margin={ov['faithfulness_margin']:+.4f} ({time.time() - t_m:.1f}s)",
                flush=True,
            )

        del model
        torch.cuda.empty_cache()

    # Select rich qualitative showcase samples for figures
    lora_c = per_model_cache["elpv_lora_cal_tau05"]
    ft_c = per_model_cache["dinov2_full_ft"]

    selected_positions: List[int] = []
    selected_tags: List[str] = []

    # Group A: 8 correctly classified showcase cells by LoRA (4 classes x Mono/Poly), highest confidence
    for mat in ("mono", "poly"):
        for cls in range(4):
            cand = np.where((val_mats == mat) & (val_labels == cls) & (lora_c["preds"] == cls))[0]
            if len(cand) > 0:
                best_pos = int(cand[np.argmax(lora_c["probs_cal"][cand, cls])])
                selected_positions.append(best_pos)
                selected_tags.append(f"showcase_{mat}_c{cls}")

    # Group B: Up to 4 Poly-Si defective cells where LoRA is RIGHT and Full-FT is WRONG
    poly_win = np.where(
        (val_mats == "poly") & (val_labels > 0) & (lora_c["preds"] == val_labels) & (ft_c["preds"] != val_labels)
    )[0]
    for k, pos in enumerate(poly_win[:4]):
        selected_positions.append(int(pos))
        selected_tags.append(f"poly_lora_win_{k}")

    # Group C: Up to 4 borderline intermediate cells (0.33 or 0.67) misclassified by LoRA (lowest confidence)
    border_err = np.where(
        np.isin(val_labels, [1, 2]) & (lora_c["preds"] != val_labels)
    )[0]
    if len(border_err) > 0:
        confs = lora_c["probs_cal"][border_err].max(axis=1)
        order_err = border_err[np.argsort(confs)]
        for k, pos in enumerate(order_err[:4]):
            selected_positions.append(int(pos))
            selected_tags.append(f"borderline_err_{k}")

    # Pack qualitative arrays (resized grayscale 224x224 + upsampled 224x224 heatmaps)
    from PIL import Image

    n_sel = len(selected_positions)
    qual_imgs = np.zeros((n_sel, 224, 224), dtype=np.uint8)
    qual_lora_gp = np.zeros((n_sel, 224, 224), dtype=np.float32)
    qual_lora_ca = np.zeros((n_sel, 224, 224), dtype=np.float32)
    qual_lora_ga = np.zeros((n_sel, 224, 224), dtype=np.float32)
    qual_ft_gp = np.zeros((n_sel, 224, 224), dtype=np.float32)
    qual_ft_ga = np.zeros((n_sel, 224, 224), dtype=np.float32)

    qual_meta = []
    for i, (pos, tag) in enumerate(zip(selected_positions, selected_tags)):
        raw_idx = int(val_idxs[pos])
        im = Image.fromarray(images_raw[raw_idx].astype(np.uint8), mode="L").resize((224, 224), Image.BICUBIC)
        qual_imgs[i] = np.asarray(im, dtype=np.uint8)
        qual_lora_gp[i] = upsample_map(lora_c["maps"]["grad_patch"][pos])
        qual_lora_ca[i] = upsample_map(lora_c["maps"]["cls_attn"][pos])
        qual_lora_ga[i] = upsample_map(lora_c["maps"]["grad_attn"][pos])
        qual_ft_gp[i] = upsample_map(ft_c["maps"]["grad_patch"][pos])
        qual_ft_ga[i] = upsample_map(ft_c["maps"]["grad_attn"][pos])
        qual_meta.append({
            "slot": i,
            "tag": tag,
            "elpv_index": raw_idx,
            "material": str(val_mats[pos]),
            "true_label": int(val_labels[pos]),
            "lora_pred": int(lora_c["preds"][pos]),
            "lora_conf": round(float(lora_c["probs_cal"][pos].max()), 4),
            "ft_pred": int(ft_c["preds"][pos]),
            "ft_conf": round(float(ft_c["probs_cal"][pos].max()), 4),
        })

    np.savez_compressed(
        out_dir / "qualitative_samples.npz",
        images=qual_imgs,
        lora_grad_patch=qual_lora_gp,
        lora_cls_attn=qual_lora_ca,
        lora_grad_attn=qual_lora_ga,
        ft_grad_patch=qual_ft_gp,
        ft_grad_attn=qual_ft_ga,
    )

    summary["qualitative_meta"] = qual_meta
    summary["elapsed_sec"] = round(time.time() - t0, 2)

    with open(out_dir / "xai_faithfulness_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "xai_curves.json", "w") as f:
        json.dump(curves_export, f, indent=2)

    print(f"\n[XAI] Complete in {time.time() - t0:.1f}s! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
