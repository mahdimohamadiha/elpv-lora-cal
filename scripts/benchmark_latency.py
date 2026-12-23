import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import build_model


@torch.no_grad()
def measure_model(cfg: dict, device: torch.device, batch_size: int = 32, warmup: int = 20, iters: int = 100) -> dict:
    model, param_stats = build_model(cfg)
    model = model.to(device).eval()

    x = torch.randn(batch_size, 3, 224, 224, device=device)
    use_amp = device.type == "cuda"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    for _ in range(warmup):
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    ms_per_batch = 1000.0 * elapsed / iters
    ms_per_img = ms_per_batch / batch_size
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2) if device.type == "cuda" else 0.0

    del model, x
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": cfg["model"]["name"],
        "adapt_mode": cfg["model"]["adapt_mode"],
        "batch_size": batch_size,
        "ms_per_image": round(ms_per_img, 4),
        "images_per_sec": round(1000.0 / ms_per_img, 2),
        "peak_vram_mb": round(peak_mb, 2),
        **param_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark inference latency and VRAM on single T4.")
    parser.add_argument("--out-json", type=str, default="outputs/paper_assets/latency_t4.json")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    suite_cfg = yaml.safe_load((REPO_ROOT / "configs/baselines.yaml").read_text(encoding="utf-8"))

    targets = [
        ("elpv_lora_cal", "vit_small_patch14_reg4_dinov2.lvd142m", "lora", True),
        ("dinov2_full_ft", "vit_small_patch14_reg4_dinov2.lvd142m", "full_ft", True),
    ]
    for k, spec in suite_cfg["baselines"].items():
        targets.append((k, spec["model_name"], "full_ft", bool(spec.get("dynamic_img_size", False))))

    results = []
    for name, mname, mode, dyn in targets:
        cfg = {
            "num_classes": 4,
            "model": {
                "name": mname,
                "pretrained": False,
                "dynamic_img_size": dyn,
                "adapt_mode": mode,
                "lora_r": 8,
                "lora_alpha": 16,
                "lora_target_modules": ["qkv", "proj"],
            },
        }
        r_b1 = measure_model(cfg, device, batch_size=1, warmup=15, iters=60)
        r_b32 = measure_model(cfg, device, batch_size=32, warmup=15, iters=60)
        entry = {"exp_name": name, "batch1": r_b1, "batch32": r_b32}
        results.append(entry)
        print(
            f"[{name:16s}] b1={r_b1['ms_per_image']:.2f} ms/img | "
            f"b32={r_b32['ms_per_image']:.2f} ms/img ({r_b32['images_per_sec']:.1f} img/s) | "
            f"VRAM={r_b32['peak_vram_mb']:.1f} MB | Trainable={r_b1['trainable_params']:,}"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved latency benchmark to: {out_path}")


if __name__ == "__main__":
    main()
