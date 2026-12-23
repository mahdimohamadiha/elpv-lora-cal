import os
import random
import numpy as np
import torch


def seed_everything(seed: int = 42, rank: int = 0) -> None:
    """Fix all RNG seeds for reproducible experiments."""
    full_seed = int(seed) + int(rank)
    os.environ["PYTHONHASHSEED"] = str(full_seed)
    random.seed(full_seed)
    np.random.seed(full_seed)
    torch.manual_seed(full_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(full_seed)
        torch.cuda.manual_seed_all(full_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Ensure deterministic DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
