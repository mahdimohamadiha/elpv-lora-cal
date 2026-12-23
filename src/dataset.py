import random
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["0.0", "0.33", "0.67", "1.0"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomRightAngleRotation:
    """Picklable right-angle rotation (0, 90, 180, 270 deg) valid for square PV cells."""

    def __call__(self, img: Image.Image) -> Image.Image:
        angle = random.choice((0, 90, 180, 270))
        if angle == 0:
            return img
        return img.rotate(angle)


def load_elpv_raw() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ELPV dataset and map defect probabilities to exact integer labels {0, 1, 2, 3}."""
    from elpv_dataset.utils import load_dataset

    images, probs, types = load_dataset()
    images = np.asarray(images)
    probs = np.asarray(probs, dtype=np.float64)
    materials = np.asarray([str(t).strip().lower() for t in types])

    # Avoid floating-point equality bugs on 1/3 and 2/3
    labels = np.round(probs * 3.0).astype(np.int64)
    if not np.all(np.isin(labels, [0, 1, 2, 3])):
        raise ValueError(f"Unexpected ELPV labels found: {np.unique(labels)}")

    return images, labels, materials


def build_transforms(img_size: int = 224, is_train: bool = True) -> transforms.Compose:
    """Build physically valid PV electroluminescence transforms (1ch->3ch RGB)."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRightAngleRotation(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class ELPVDataset(Dataset):
    """PyTorch Dataset wrapping preloaded ELPV arrays."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        materials: np.ndarray,
        indices: np.ndarray,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.images = images
        self.labels = labels
        self.materials = materials
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int):
        idx = int(self.indices[pos])
        img_arr = self.images[idx]
        if img_arr.ndim == 2:
            img = Image.fromarray(img_arr.astype(np.uint8), mode="L").convert("RGB")
        else:
            img = Image.fromarray(img_arr.astype(np.uint8)).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return {
            "image": img,
            "label": int(self.labels[idx]),
            "material": str(self.materials[idx]),
            "index": idx,
        }
