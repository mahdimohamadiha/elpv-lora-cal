from typing import Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True,
    grad_clip: float = 1.0,
) -> float:
    """Train one epoch using FP16 AMP + GradScaler (T4 safe) with float32 loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        bs = images.size(0)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss detected during training: {loss.item()}")

        scaler.scale(loss).backward()
        if grad_clip > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=grad_clip
            )
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach().item()) * bs
        total_samples += bs

    if dist.is_available() and dist.is_initialized():
        stats = torch.tensor([total_loss, float(total_samples)], device=device, dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss, total_samples = float(stats[0].item()), int(stats[1].item())

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def collect_val_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run validation on rank 0 (no DistributedSampler padding) and return float32 logits."""
    model.eval()
    all_logits = []
    all_labels = []
    all_materials = []
    all_indices = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(batch["label"].numpy())
        all_materials.extend(batch["material"])
        all_indices.append(batch["index"].numpy())

    return (
        np.concatenate(all_logits, axis=0).astype(np.float32),
        np.concatenate(all_labels, axis=0).astype(np.int64),
        np.asarray(all_materials),
        np.concatenate(all_indices, axis=0).astype(np.int64),
    )
