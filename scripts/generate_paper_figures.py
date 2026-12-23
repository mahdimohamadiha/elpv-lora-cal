#!/usr/bin/env python3
"""Generate all 5 IEEE-style vector PDF figures for the ELPV-LoRA-Cal ICEE 2027 manuscript.

Figures produced in ``--out-dir``:
  1. fig1_dataset_samples.pdf      : 2x4 grid of authentic Mono-Si and Poly-Si ELPV cells.
  2. fig2_workflow.pdf             : High-level end-to-end ELPV-LoRA-Cal pipeline diagram.
  3. fig3_pareto_efficiency.pdf    : Macro-F1 and Balanced Accuracy vs. trainable parameters.
  4. fig4_tau_calibration_tradeoff.pdf : Logit-adjustment tau sweep and OOF reliability curves.
  5. fig5_confusion_and_material.pdf   : Normalized OOF confusion matrix and Mono/Poly symmetry.
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

# --- Global IEEE Typography & Style (spacious 6.8 in canvas scaled cleanly to 1 column) ---
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#1E293B",
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.8,
})

# Unified Harmonized Palette (Teal + Crimson + Slate + Warm Amber)
TEAL = "#1B7F79"
TEAL_LIGHT = "#E6F4F3"
CRIMSON = "#B83A3A"
CRIMSON_LIGHT = "#FCECEC"
SLATE = "#334155"
SLATE_MID = "#64748B"
SLATE_LIGHT = "#F1F5F9"
AMBER = "#B45309"


def save_fig(fig, out_dir, stem):
    pdf_path = os.path.join(out_dir, f"{stem}.pdf")
    png_path = os.path.join(out_dir, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} ({os.path.getsize(pdf_path)} bytes)")


# ============================================================
# FIG 1: Authentic ELPV Dataset Samples (2x4 Grid)
# ============================================================
def make_fig1_dataset_samples(samples_dir, out_dir):
    fig, axes = plt.subplots(2, 4, figsize=(5.4, 2.9), dpi=300)
    plt.subplots_adjust(wspace=0.06, hspace=0.08)

    col_labels = ["0.0", "0.33", "0.67", "1.0"]
    row_labels = ["Mono-Si", "Poly-Si"]
    keys = [
        ["mono_00.png", "mono_033.png", "mono_067.png", "mono_10.png"],
        ["poly_00.png", "poly_033.png", "poly_067.png", "poly_10.png"],
    ]

    for r in range(2):
        for c in range(4):
            ax = axes[r, c]
            img = Image.open(os.path.join(samples_dir, keys[r][c])).convert("L")
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#475569")
                sp.set_linewidth(0.8)
            if r == 0:
                ax.set_title(col_labels[c], fontsize=11.0, pad=5, color="#0F172A")
            if c == 0:
                ax.set_ylabel(row_labels[r], fontsize=10.5, labelpad=6, color="#0F172A")

    save_fig(fig, out_dir, "fig1_dataset_samples")


# ============================================================
# FIG 2: Clean, Minimalist High-Level Workflow Diagram
# ============================================================
def make_fig2_workflow(out_dir):
    fig, ax = plt.subplots(figsize=(7.2, 1.24), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 20)
    ax.axis("off")

    def draw_box(x, y, w, h, title, subtitle, fc, ec, title_color="#0F172A", sub_color="#334155"):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.30,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=0.9
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=7.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center",
                fontsize=6.2, color=sub_color, linespacing=1.24)

    def draw_arrow(x1, y1, x2, y2, color=SLATE):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.23,head_length=0.38",
                            color=color, lw=0.95, shrinkA=0, shrinkB=0)
        )

    # Subtle phase backdrops
    p1 = mpatches.FancyBboxPatch(
        (0.5, 0.9), 60.5, 18.0,
        boxstyle="round,pad=0.22,rounding_size=1.1",
        facecolor="#FAFCFC", edgecolor="#CBD5E1", linewidth=0.7, linestyle="--"
    )
    ax.add_patch(p1)
    ax.text(30.75, 17.4, "(a) Parameter-Efficient Training", ha="center", va="center",
            fontsize=7.0, color=SLATE)

    p2 = mpatches.FancyBboxPatch(
        (63.2, 0.9), 36.3, 18.0,
        boxstyle="round,pad=0.22,rounding_size=1.1",
        facecolor="#FDF9F9", edgecolor="#E2C7C7", linewidth=0.7, linestyle="--"
    )
    ax.add_patch(p2)
    ax.text(81.35, 17.4, "(b) Calibration and Inference", ha="center", va="center",
            fontsize=7.0, color=CRIMSON)

    # 5 clean, airy blocks
    y0, h0 = 2.6, 12.6
    draw_box(2.0, y0, 15.5, h0, "EL Cell Input", "Mono-Si & Poly-Si\n224 × 224", SLATE_LIGHT, SLATE_MID)
    draw_box(20.5, y0, 19.5, h0, "DINOv2 + LoRA", "Frozen Backbone\n1.03% Trainable", TEAL_LIGHT, TEAL, title_color="#0F4C48")
    draw_box(43.0, y0, 16.5, h0, "Logit Adjustment", r"$z + \tau \log \pi$" + "\n(FP32 Loss)", TEAL_LIGHT, TEAL, title_color="#0F4C48")
    draw_box(64.8, y0, 15.6, h0, "Temp. Scaling", r"Cross-Fitted $T_k$" + "\n(L-BFGS)", CRIMSON_LIGHT, CRIMSON, title_color="#8A2424")
    draw_box(83.2, y0, 14.8, h0, "Severity Output", "4-Class Grade\n& Confidence", "#FFFFFF", SLATE)

    # Arrows
    ym = y0 + h0 / 2
    draw_arrow(17.9, ym, 20.1, ym, SLATE)
    draw_arrow(40.4, ym, 42.6, ym, TEAL)
    draw_arrow(59.9, ym, 64.4, ym, CRIMSON)
    draw_arrow(80.8, ym, 82.8, ym, CRIMSON)

    save_fig(fig, out_dir, "fig2_workflow")


# ============================================================
# FIG 3: Pareto Efficiency Frontier (Spacious 6.8 x 2.75 in)
# ============================================================
def make_fig3_pareto(df, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.75), dpi=300)
    plt.subplots_adjust(wspace=0.28)

    # Distinct, non-overlapping (dx, dy, ha) offsets per panel
    # LoRA labels placed in wide-open left space (< 0.23M); FT labels placed cleanly near 22M
    offsets_a = {
        "dinov2_linear_probe": (7, -3, "left"),
        "resnet50": (-8, -3, "right"),
        "efficientnet_b0": (-6, -13, "center"),
        "vit_small_sup": (-8, -10, "right"),
        "dinov2_full_ft": (-6, 8, "right"),
        "dinov2_lora_la_tau05": (-8, 6, "right"),
        "elpv_lora_cal": (-8, -11, "right"),
    }
    offsets_b = {
        "dinov2_linear_probe": (7, -3, "left"),
        "resnet50": (-8, -3, "right"),
        "efficientnet_b0": (-6, -13, "center"),
        "vit_small_sup": (-8, -10, "right"),
        "dinov2_full_ft": (-6, 8, "right"),
        "dinov2_lora_la_tau05": (-8, -3, "right"),
        "elpv_lora_cal": (-8, 2, "right"),
    }

    style_map = {
        "dinov2_linear_probe": ("Linear Probe", SLATE_MID, "s", 40),
        "resnet50": ("ResNet-50", SLATE_MID, "o", 40),
        "swin_tiny": ("Swin-T", SLATE_MID, "o", 40),
        "efficientnet_b0": ("EffNet-B0", SLATE_MID, "o", 40),
        "convnext_tiny": ("ConvNeXt-T", SLATE_MID, "o", 40),
        "vit_small_sup": ("ViT-S/16", SLATE, "o", 45),
        "dinov2_full_ft": ("DINOv2 FT", SLATE, "^", 52),
        "dinov2_lora_ce": ("LoRA-CE", TEAL, "D", 48),
        "dinov2_lora_la_tau05": (r"LoRA ($\tau=0.5$)", CRIMSON, "*", 115),
        "elpv_lora_cal": (r"LoRA ($\tau=1.0$)", AMBER, "*", 115),
    }

    label_set = {
        "dinov2_linear_probe", "resnet50", "efficientnet_b0",
        "vit_small_sup", "dinov2_full_ft", "dinov2_lora_la_tau05", "elpv_lora_cal"
    }

    for ax, col, ylabel, panel, off_map in [
        (ax1, "macro_f1_mean", "Macro-F1", "(a)", offsets_a),
        (ax2, "bal_acc_mean", "Balanced Accuracy", "(b)", offsets_b),
    ]:
        for _, row in df.iterrows():
            exp = row["run"]
            if exp not in style_map:
                continue
            label, color, marker, size = style_map[exp]
            x = row["trainable_params"] / 1e6
            y = row[col]
            ax.scatter(x, y, c=color, marker=marker, s=size, zorder=4, edgecolors="white", linewidths=0.5)
            if exp in label_set:
                ox, oy, ha = off_map[exp]
                ax.annotate(
                    label, (x, y), xytext=(ox, oy), textcoords="offset points",
                    ha=ha, fontsize=8.0,
                    color=color if color in (CRIMSON, AMBER, TEAL) else "#334155"
                )

        ax.set_xscale("log")
        ax.set_xlim(7e-4, 85)
        ax.set_xlabel("Trainable Parameters (M)", labelpad=4)
        ax.set_ylabel(ylabel, labelpad=4)
        ax.set_title(panel, fontsize=11.5, pad=6)
        ax.grid(True, which="major", linestyle=":", linewidth=0.6, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.set_ylim(0.45, 0.675)
    ax2.set_ylim(0.45, 0.70)

    save_fig(fig, out_dir, "fig3_pareto_efficiency")


# ============================================================
# FIG 4: Tau Trade-off & OOF Reliability Curves (Spacious 6.8 x 2.75 in)
# ============================================================
def fit_temp(logits, labels):
    def nll(eta):
        T = np.exp(np.clip(eta[0], -4.0, 4.0))
        z = logits / T
        z = z - z.max(axis=1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -log_p[np.arange(len(labels)), labels].mean()
    res = minimize(nll, x0=[0.0], method="L-BFGS-B", bounds=[(-4.0, 4.0)])
    return float(np.exp(res.x[0]))


def compute_reliability(runs_dir, exp_name, calibrated=True, n_bins=10):
    folds_logits, folds_labels = [], []
    for k in range(5):
        d = np.load(os.path.join(runs_dir, exp_name, f"val_logits_fold{k}.npz"))
        folds_logits.append(d["logits"].astype(np.float64))
        folds_labels.append(d["labels"].astype(int))

    probs_all, labels_all = [], []
    for k in range(5):
        if calibrated:
            tr_z = np.concatenate([folds_logits[j] for j in range(5) if j != k], axis=0)
            tr_y = np.concatenate([folds_labels[j] for j in range(5) if j != k], axis=0)
            T = fit_temp(tr_z, tr_y)
        else:
            T = 1.0
        z = folds_logits[k] / T
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        probs_all.append(p)
        labels_all.append(folds_labels[k])

    probs = np.concatenate(probs_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys = [], []
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i > 0 else (conf >= edges[i]) & (conf <= edges[i + 1])
        if m.sum() >= 10:
            xs.append(conf[m].mean())
            ys.append(acc[m].mean())
    return np.array(xs), np.array(ys)


def make_fig4_tau_calibration(df, runs_dir, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.75), dpi=300)
    plt.subplots_adjust(wspace=0.28)

    taus = [0.0, 0.5, 1.0]
    exps = ["dinov2_lora_ce", "dinov2_lora_la_tau05", "elpv_lora_cal"]
    sub = df.set_index("run").loc[exps]

    ax1.plot(taus, sub["bal_acc_mean"], marker="o", ms=6.2, lw=1.8, color=CRIMSON, label="Balanced Acc")
    ax1.plot(taus, sub["macro_f1_mean"], marker="s", ms=5.8, lw=1.8, color=TEAL, label="Macro-F1")
    ax1.plot(taus, sub["acc_mean"], marker="^", ms=6.0, lw=1.6, ls="--", color=SLATE_MID, label="Overall Acc")

    ax1.set_xticks(taus)
    ax1.set_xlim(-0.1, 1.1)
    ax1.set_ylim(0.58, 0.87)
    ax1.set_xlabel(r"Logit Adjustment $\tau$", labelpad=4)
    ax1.set_ylabel("Score", labelpad=4)
    ax1.set_title("(a)", fontsize=11.5, pad=6)
    ax1.grid(True, linestyle=":", linewidth=0.6, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    # Place legend cleanly in the open middle band (0.69-0.78) so zero curve overlap!
    ax1.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.52),
               handlelength=1.8, labelspacing=0.35)

    ax2.plot([0, 1], [0, 1], ls="--", lw=1.0, color="#94A3B8", zorder=1)
    vx, vy = compute_reliability(runs_dir, "vit_small_sup", calibrated=False, n_bins=10)
    ux, uy = compute_reliability(runs_dir, "dinov2_lora_la_tau05", calibrated=False, n_bins=10)
    cx, cy = compute_reliability(runs_dir, "dinov2_lora_la_tau05", calibrated=True, n_bins=10)

    ax2.plot(vx, vy, marker="x", ms=5.5, lw=1.4, ls=":", color=SLATE_MID, label="ViT-S Uncal")
    ax2.plot(ux, uy, marker="s", ms=5.0, lw=1.5, ls="--", color=AMBER, label="LoRA Uncal")
    ax2.plot(cx, cy, marker="o", ms=5.5, lw=1.9, color=TEAL, label="LoRA Cal")

    ax2.set_xlim(0.25, 1.02)
    ax2.set_ylim(0.25, 1.02)
    ax2.set_xlabel("Mean Predicted Confidence", labelpad=4)
    ax2.set_ylabel("Empirical Accuracy", labelpad=4)
    ax2.set_title("(b)", fontsize=11.5, pad=6)
    ax2.grid(True, linestyle=":", linewidth=0.6, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper left", handlelength=1.8, labelspacing=0.35)

    save_fig(fig, out_dir, "fig4_tau_calibration_tradeoff")


# ============================================================
# FIG 5: Confusion Matrix & Material Symmetry (Spacious 6.8 x 2.8 in, Teal + Crimson)
# ============================================================
def make_fig5_confusion_material(df, runs_dir, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.22]})
    plt.subplots_adjust(wspace=0.34)

    preds_all, labels_all = [], []
    for k in range(5):
        d = np.load(os.path.join(runs_dir, "dinov2_lora_la_tau05", f"val_logits_fold{k}.npz"))
        preds_all.append(d["logits"].argmax(axis=1))
        labels_all.append(d["labels"].astype(int))
    preds = np.concatenate(preds_all)
    labels = np.concatenate(labels_all)

    cm = np.zeros((4, 4), dtype=int)
    for y_t, y_p in zip(labels, preds):
        cm[y_t, y_p] += 1
    cm_norm = cm / cm.sum(axis=1, keepdims=True) * 100.0

    teal_cmap = LinearSegmentedColormap.from_list("ieee_teal", ["#F7FAFA", "#B2DFDB", "#2A9D8F", "#125A55"])
    ax1.imshow(cm_norm, cmap=teal_cmap, vmin=0, vmax=92, aspect="equal")

    classes = ["0.0", "0.33", "0.67", "1.0"]
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels(classes)
    ax1.set_yticklabels(classes)
    ax1.set_xlabel("Predicted Class", labelpad=4)
    ax1.set_ylabel("True Class", labelpad=4)
    ax1.set_title("(a)", fontsize=11.5, pad=6)

    for i in range(4):
        for j in range(4):
            val = cm_norm[i, j]
            txt_color = "white" if val > 48 else "#1E293B"
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.4, color=txt_color)

    models = [
        ("Swin-T", "swin_tiny"),
        ("ViT-S", "vit_small_sup"),
        ("DINO FT", "dinov2_full_ft"),
        ("LoRA 0.5", "dinov2_lora_la_tau05"),
        ("LoRA 1.0", "elpv_lora_cal"),
    ]
    sub = df.set_index("run")
    mono_vals = [sub.loc[e, "mono_macro_f1"] for _, e in models]
    poly_vals = [sub.loc[e, "poly_macro_f1"] for _, e in models]

    x = np.arange(len(models))
    w = 0.36
    ax2.bar(x - w / 2, mono_vals, width=w, color=TEAL, edgecolor="white", linewidth=0.5, label="Mono-Si")
    ax2.bar(x + w / 2, poly_vals, width=w, color=CRIMSON, edgecolor="white", linewidth=0.5, label="Poly-Si")

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in models], rotation=18, ha="right", fontsize=8.8)
    ax2.set_ylim(0.54, 0.705)
    ax2.set_ylabel("Macro-F1", labelpad=4)
    ax2.set_title("(b)", fontsize=11.5, pad=6)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", ncol=2, columnspacing=1.0, handlelength=1.2)

    save_fig(fig, out_dir, "fig5_confusion_and_material")


def main():
    parser = argparse.ArgumentParser(description="Generate all 5 IEEE figures for ELPV-LoRA-Cal.")
    parser.add_argument("--runs-dir", default="outputs/runs")
    parser.add_argument("--csv-path", default="outputs/paper_assets/oof_comparison.csv")
    parser.add_argument("--samples-dir", default="paper/elpv_samples")
    parser.add_argument("--out-dir", default="paper/figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv_path)

    if os.path.isdir(args.samples_dir):
        make_fig1_dataset_samples(args.samples_dir, args.out_dir)
    make_fig2_workflow(args.out_dir)
    make_fig3_pareto(df, args.out_dir)
    make_fig4_tau_calibration(df, args.runs_dir, args.out_dir)
    make_fig5_confusion_material(df, args.runs_dir, args.out_dir)


if __name__ == "__main__":
    main()
