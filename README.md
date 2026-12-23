# ELPV-LoRA-Cal

Official PyTorch implementation of **Explainable and Calibrated LoRA Adaptation for Photovoltaic Electroluminescence Defect Classification**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)

## Overview

**ELPV-LoRA-Cal** performs four-class photovoltaic (PV) solar cell defect severity grading on electroluminescence (EL) images by combining four components:

1. **Frozen Self-Supervised Backbone:** `timm/vit_small_patch14_reg4_dinov2.lvd142m` (`dynamic_img_size=True`, $224 \times 224$) with four learnable register tokens.
2. **LoRA Adaptation:** Rank $r=8, \alpha=16$ adapters on `qkv` and `proj` projections (**230,500** trainable parameters — **1.03%** of the backbone, zero extra inference latency once algebraically merged).
3. **Prior-Aware Logit Adjustment:** Full-precision (`float32`) fold-specific log-prior shifting ($\tau \in \{0.0, 0.5, 1.0\}$) for severe `14.23:1` class imbalance.
4. **Calibration & Transformer XAI:** Leak-free cross-fitted `float32` Temperature Scaling and native last-block `[CLS]`-to-patch self-attention verified via full 5-fold RISE Deletion/Insertion AUC.

## Dataset & Split Protocol

- **Dataset:** Public [ELPV dataset](https://github.com/zae-bayern/elpv-dataset) (2,624 grayscale $300 \times 300$ EL cell images: 1,074 Mono-Si, 1,550 Poly-Si; 4 severity classes `0.0`, `0.33`, `0.67`, `1.0`).
- **Splits:** Deterministic Stratified 5-Fold CV jointly stratified on `(severity_class, material_type)` (`seed=42`), saved in `outputs/splits/elpv_5fold.csv`.

## 5-Fold CV Results (10 Models / 50 Folds)

| Model | Trainable Params | Macro-F1 (Mean ± Std) | Bal. Acc | Acc | F1 (`0.67`) | Mono / Poly MF1 | ECE-15 (Uncal → Cal) | Brier (Cal) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dinov2_linear_probe` | 1,540 (0.01%) | 0.4798 ± 0.0314 | 0.4780 | 0.7660 | 0.000 | 0.467 / 0.493 | 0.058 → 0.023 | 0.3368 |
| `resnet50` | 23,516,228 (100%) | 0.5311 ± 0.0110 | 0.5203 | 0.7957 | 0.000 | 0.520 / 0.539 | 0.037 → 0.046 | 0.3117 |
| `swin_tiny` | 27,522,430 (100%) | 0.6080 ± 0.0151 | 0.5996 | 0.8186 | 0.160 | 0.632 / 0.579 | 0.085 → 0.056 | 0.2895 |
| `efficientnet_b0` | 4,012,672 (100%) | 0.6124 ± 0.0213 | 0.5984 | 0.8152 | 0.172 | 0.601 / 0.621 | 0.088 → 0.053 | 0.2923 |
| `convnext_tiny` | 27,823,204 (100%) | 0.6216 ± 0.0068 | 0.6133 | 0.8178 | 0.204 | 0.629 / 0.618 | 0.087 → 0.025 | 0.2721 |
| `vit_small_sup` | 21,667,204 (100%) | 0.6314 ± 0.0257 | 0.6177 | 0.8205 | 0.228 | 0.656 / 0.612 | 0.120 → 0.021 | 0.2768 |
| `dinov2_full_ft` | 22,058,884 (100%) | 0.6372 ± 0.0280 | 0.6300 | **0.8323** | 0.232 | 0.671 / 0.603 | 0.076 → 0.051 | 0.2822 |
| `dinov2_lora_ce` ($\tau=0.0$) | **230,500 (1.03%)** | 0.6368 ± 0.0440 | 0.6215 | 0.8319 | 0.249 | 0.650 / 0.622 | 0.073 → **0.020** | **0.2576** |
| **`dinov2_lora_la_tau05` ($\tau=0.5$, Proposed)** | **230,500 (1.03%)** | **0.6381 ± 0.0186** | 0.6460 | 0.8125 | **0.266** | 0.647 / 0.627 | 0.058 → 0.025 | 0.2816 |
| **`elpv_lora_cal` ($\tau=1.0$)** | **230,500 (1.03%)** | 0.6325 ± 0.0160 | **0.6659** | 0.7885 | 0.241 | **0.634 / 0.627** | **0.053** → 0.032 | 0.3149 |

## Extended Statistical, Calibration & Full 5-Fold XAI Verification

All extended verification tables and JSON logs are archived under `outputs/advisor_revisions/`:

- **3-Seed × 5-Fold Reproducibility (15 Folds):** Macro-F1 **`0.6335 ± 0.0062`** across seeds `{42, 123, 2026}`.
- **Paired Bootstrap Significance (vs. `dinov2_full_ft`, 10,000 resamples):** Statistically equivalent Macro-F1 (`p = 0.9746`) with **96× fewer trainable parameters**, while significantly reducing pooled 15-bin Calibrated ECE (**`0.0224`** vs. `0.0510`, **`p = 0.0012`**).
- **Calibration Granularity:** Stable across $M \in \{5, 10, 15, 20, 25\}$ bins with Adaptive ECE = **`0.0247`**.
- **Register-Token Ablation (`4` vs. `0` registers):** Four learnable register tokens significantly reduce uncalibrated ECE (**`p = 0.0010`**).
- **Full 5-Fold XAI Faithfulness ($N=2,624$ ELPV cells):** Native `[CLS]`-to-patch self-attention achieves overall RISE faithfulness margin **`+0.1062 ± 0.0298`** (**`+0.5002`** on severe `1.0` defects) versus `-0.0004` for random masking.
- **Single-T4 Inference (FP16, `batch_size=32`):** `1.77 ms/cell` unmerged (**`1.52 ms/cell`** when LoRA weights are merged), with the lowest peak GPU VRAM among all benchmarked models (**`211.2 MB`**).

## Reproducing the Results

```bash
pip install -r requirements.txt

# 1. Generate deterministic 5-fold stratified splits (already archived in outputs/splits/)
python scripts/prepare_splits.py

# 2. Train ELPV-LoRA-Cal (5-fold CV via PyTorch DDP; set --nproc 1 for single GPU)
python scripts/run_suite.py --exps dinov2_lora_la_tau05 --fold all --nproc 2
# Other experiment keys: elpv_lora_cal (tau=1.0), dinov2_lora_ce (tau=0.0), dinov2_full_ft,
# dinov2_linear_probe, vit_small_sup, convnext_tiny, swin_tiny, efficientnet_b0, resnet50

# 3. Aggregate 5-fold OOF metrics, cross-fitted calibration, and Mono/Poly symmetry
python scripts/evaluate_oof.py

# 4. Run statistical significance, calibration granularity, and multi-seed / register ablations
python scripts/run_advisor_stats_and_cal.py

# 5. Run full 5-fold quantitative Transformer XAI faithfulness audit (N = 2,624)
python scripts/run_xai_5fold.py

# 6. Benchmark FP16 inference latency and peak VRAM
python scripts/benchmark_latency.py
```

Ready-to-run Kaggle 2×T4 notebooks are also provided under `kaggle/` (including `run_day5_advisor_experiments.ipynb` for multi-seed, register ablation, statistical verification, and full 5-fold XAI).

## Repository Structure

```text
elpv-lora-cal/
├── configs/       # Experiment YAML configurations
├── kaggle/        # Reproducible Kaggle 2xT4 DDP training, ablation, and XAI notebooks
├── outputs/       # Fixed 5-fold splits, OOF logits/summaries, latency, XAI & advisor_revisions/
├── scripts/       # Split, DDP training, OOF evaluation, stats/calibration, XAI & latency scripts
├── src/           # Dataset, DINOv2+LoRA models, Logit Adjustment, calibration & metrics
└── LICENSE        # MIT License
```

## License

Released under the [MIT License](LICENSE).
