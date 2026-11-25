"""Load the bundled scikit-learn dataset and define its reproducible split."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.20
IMAGE_SHAPE = (8, 8)
PIXEL_MAX = 16.0
LABELS = tuple(range(10))


@dataclass(frozen=True)
class DigitDataset:
    images: np.ndarray
    targets: np.ndarray


@lru_cache(maxsize=1)
def get_digits() -> DigitDataset:
    """Return read-only 8 × 8 intensities in [0, 16] and integer labels."""
    source = load_digits()
    images = source.images.astype(np.float32)
    targets = source.target.astype(np.int64)
    images.setflags(write=False)
    targets.setflags(write=False)
    return DigitDataset(images, targets)


def split_indices(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return stable train and test indices with proportional class counts."""
    return train_test_split(
        np.arange(len(targets)),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=targets,
    )


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Map known dataset intensities to an 8-bit display scale."""
    return np.rint(np.clip(image, 0, PIXEL_MAX) * (255 / PIXEL_MAX)).astype(np.uint8)
