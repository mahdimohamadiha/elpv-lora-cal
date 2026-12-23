from typing import Any, Dict, Tuple

import timm
import torch.nn as nn


def _detect_head_module_name(model: nn.Module) -> str:
    """Detect classifier head top-level attribute name across timm architectures."""
    for candidate in ("head", "fc", "classifier"):
        if hasattr(model, candidate):
            return candidate
    raise ValueError(f"Could not detect classifier head on model type {type(model).__name__}")


def count_parameters(model: nn.Module) -> Dict[str, Any]:
    """Return total and trainable parameter counts and percentage."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100.0 * trainable / max(total, 1)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": round(pct, 4),
    }


def build_model(cfg: Dict[str, Any]) -> Tuple[nn.Module, Dict[str, Any]]:
    """Build timm backbone and apply requested adaptation mode (lora, linear_probe, full_ft)."""
    mcfg = cfg["model"]
    model_name = mcfg["name"]
    num_classes = int(cfg["num_classes"])
    pretrained = bool(mcfg.get("pretrained", True))
    adapt_mode = str(mcfg.get("adapt_mode", "lora")).lower()

    create_kwargs: Dict[str, Any] = {
        "pretrained": pretrained,
        "num_classes": num_classes,
    }
    if mcfg.get("dynamic_img_size", False):
        create_kwargs["dynamic_img_size"] = True

    model = timm.create_model(model_name, **create_kwargs)
    head_name = _detect_head_module_name(model)

    if adapt_mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=int(mcfg.get("lora_r", 8)),
            lora_alpha=int(mcfg.get("lora_alpha", 16)),
            lora_dropout=float(mcfg.get("lora_dropout", 0.05)),
            target_modules=list(mcfg.get("lora_target_modules", ["qkv", "proj"])),
            bias="none",
            modules_to_save=[head_name],
        )
        model = get_peft_model(model, lora_cfg)
    elif adapt_mode == "linear_probe":
        for p in model.parameters():
            p.requires_grad = False
        head_mod = getattr(model, head_name)
        for p in head_mod.parameters():
            p.requires_grad = True
    elif adapt_mode == "full_ft":
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unsupported adapt_mode: {adapt_mode}")

    param_stats = count_parameters(model)
    if param_stats["trainable_params"] == 0:
        raise RuntimeError("Model has 0 trainable parameters! Check head/LoRA configuration.")

    return model, param_stats
