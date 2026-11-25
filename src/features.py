"""Shared pixel and gradient features for training, inference and visualization."""

import cv2
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from skimage.feature import hog

from src.data import IMAGE_SHAPE, PIXEL_MAX

HOG_SIZE = 32
HOG_OPTIONS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


def digit_batch(images: np.ndarray) -> np.ndarray:
    values = np.asarray(images, dtype=np.float32)
    if values.ndim == 2 and values.shape == IMAGE_SHAPE:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[1:] != IMAGE_SHAPE or len(values) == 0:
        raise ValueError("Expected one 8 × 8 digit or a batch of 8 × 8 digits.")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > PIXEL_MAX:
        raise ValueError("Digit intensities must be finite and in [0, 16].")
    return values


def _hog_input(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image / PIXEL_MAX, (HOG_SIZE, HOG_SIZE), interpolation=cv2.INTER_LINEAR)


def hog_visualization(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the descriptor and its gradient-orientation illustration."""
    digit = digit_batch(image)
    if len(digit) != 1:
        raise ValueError("HOG visualization takes one digit at a time.")
    return hog(_hog_input(digit[0]), visualize=True, **HOG_OPTIONS)


class DigitFeatures(TransformerMixin, BaseEstimator):
    """A cloneable pipeline step with identical training and inference behavior."""

    def __init__(self, representation: str = "pixels"):
        self.representation = representation

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "DigitFeatures":
        digit_batch(X)
        if self.representation not in {"pixels", "hog"}:
            raise ValueError(f"Unknown feature representation: {self.representation}")
        self.representation_ = self.representation
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "representation_")
        images = digit_batch(X)
        if self.representation_ == "pixels":
            return images.reshape(len(images), -1) / PIXEL_MAX
        return np.stack([hog(_hog_input(image), **HOG_OPTIONS) for image in images])
