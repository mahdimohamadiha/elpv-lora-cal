from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """Post-Hoc Temperature Scaling optimized strictly in float32 via L-BFGS.

    Parameterizes T = exp(log_t) > 0 to guarantee positive temperature and preserve
    Top-1 argmax predictions identically.
    """

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.tensor([float(np.log(init_temp))], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_t.detach()).item())

    def fit(self, logits: np.ndarray, labels: np.ndarray, max_iter: int = 100) -> Dict[str, float]:
        logits_t = torch.as_tensor(logits, dtype=torch.float32)
        labels_t = torch.as_tensor(labels, dtype=torch.long)

        with torch.no_grad():
            nll_before = float(F.cross_entropy(logits_t, labels_t).item())

        optimizer = torch.optim.LBFGS(
            [self.log_t],
            lr=0.1,
            max_iter=int(max_iter),
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            log_t_clamped = torch.clamp(self.log_t, min=-4.0, max=4.0)
            temp = torch.exp(log_t_clamped)
            loss = F.cross_entropy(logits_t / temp, labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)

        with torch.no_grad():
            self.log_t.clamp_(-4.0, 4.0)
            temp_val = float(torch.exp(self.log_t).item())
            nll_after = float(F.cross_entropy(logits_t / temp_val, labels_t).item())

        # Fallback guard: never worsen NLL
        if not np.isfinite(temp_val) or nll_after > nll_before + 1e-8:
            with torch.no_grad():
                self.log_t.zero_()
            temp_val = 1.0
            nll_after = nll_before

        return {
            "temperature": round(temp_val, 6),
            "nll_before": round(nll_before, 6),
            "nll_after": round(nll_after, 6),
        }

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return np.asarray(logits, dtype=np.float32) / np.float32(self.temperature)
