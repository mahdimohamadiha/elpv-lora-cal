import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import CLASS_NAMES, load_elpv_raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect ELPV dataset and generate fixed Stratified 5-Fold splits.")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv", type=str, default="outputs/splits/elpv_5fold.csv")
    args = parser.parse_args()

    images, labels, materials = load_elpv_raw()

    # Strict dataset integrity assertions
    assert images.shape == (2624, 300, 300), f"Unexpected image shape: {images.shape}"
    n_mono = int(np.sum(materials == "mono"))
    n_poly = int(np.sum(materials == "poly"))
    assert n_mono == 1074 and n_poly == 1550, f"Unexpected material counts: mono={n_mono}, poly={n_poly}"

    class_counts = [int(np.sum(labels == c)) for c in range(4)]
    expected_counts = [1508, 295, 106, 715]
    assert class_counts == expected_counts, f"Unexpected class counts: {class_counts} != {expected_counts}"

    stratify_key = np.asarray([f"{lbl}_{mat}" for lbl, mat in zip(labels, materials)])
    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    folds = np.full(len(labels), -1, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(skf.split(np.zeros(len(labels)), stratify_key)):
        folds[val_idx] = fold_idx
    assert np.all(folds >= 0), "Some samples were not assigned to any fold."

    df = pd.DataFrame(
        {
            "idx": np.arange(len(labels), dtype=np.int64),
            "label": labels,
            "severity": [CLASS_NAMES[c] for c in labels],
            "material": materials,
            "stratify_key": stratify_key,
            "fold": folds,
        }
    )

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    summary = {
        "total_samples": int(len(df)),
        "image_shape": list(images.shape[1:]),
        "material_counts": {"mono": n_mono, "poly": n_poly},
        "class_counts": {name: cnt for name, cnt in zip(CLASS_NAMES, class_counts)},
        "imbalance_ratio": round(max(class_counts) / min(class_counts), 2),
        "n_splits": args.n_splits,
        "seed": args.seed,
        "fold_class_distribution": {},
        "fold_material_distribution": {},
    }

    print("=" * 72)
    print(f"ELPV Dataset Verified: N={len(df)}, shape={images.shape[1:]}, mono={n_mono}, poly={n_poly}")
    print(f"Class counts: {summary['class_counts']} (Imbalance ratio: {summary['imbalance_ratio']}:1)")
    print("-" * 72)
    for f in range(args.n_splits):
        sub = df[df["fold"] == f]
        c_dist = {name: int((sub["label"] == c).sum()) for c, name in enumerate(CLASS_NAMES)}
        m_dist = {m: int((sub["material"] == m).sum()) for m in ("mono", "poly")}
        summary["fold_class_distribution"][f"fold_{f}"] = c_dist
        summary["fold_material_distribution"][f"fold_{f}"] = m_dist
        print(f"Fold {f} (N={len(sub):3d}) | Classes: {c_dist} | Materials: {m_dist}")
    print("=" * 72)

    summary_path = out_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved splits to:  {out_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()
