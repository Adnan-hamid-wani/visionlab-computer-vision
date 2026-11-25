"""Apply reproducible perturbations and measure held-out sensitivity."""

import cv2
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from src.data import PIXEL_MAX, SEED
from src.features import digit_batch

PERTURBATIONS = {
    "noise": {"label": "Gaussian noise", "unit": "intensity σ", "levels": (0, 1, 2, 3, 4, 5, 6)},
    "blur": {"label": "Gaussian blur", "unit": "pixels σ", "levels": (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5)},
    "rotation": {"label": "Rotation", "unit": "degrees counterclockwise", "levels": (0, 5, 10, 15, 20, 25, 30)},
}


def perturb(
    images: np.ndarray, kind: str, severity: float, *, seed: int = SEED
) -> np.ndarray:
    digits = digit_batch(images)
    if kind not in PERTURBATIONS or not 0 <= severity <= max(PERTURBATIONS[kind]["levels"]):
        raise ValueError("Choose a supported perturbation and severity.")
    if severity == 0:
        return digits.copy()
    if kind == "noise":
        noise = np.random.default_rng(seed).normal(0, severity, size=digits.shape)
        return np.clip(digits + noise, 0, PIXEL_MAX).astype(np.float32)
    if kind == "blur":
        transformed = np.stack([cv2.GaussianBlur(digit, (0, 0), severity) for digit in digits])
    else:
        matrix = cv2.getRotationMatrix2D((3.5, 3.5), severity, 1)
        transformed = np.stack([
            cv2.warpAffine(digit, matrix, (8, 8), flags=cv2.INTER_LINEAR) for digit in digits
        ])
    return np.clip(transformed, 0, PIXEL_MAX)


def experiment(
    model: Pipeline,
    images: np.ndarray,
    targets: np.ndarray,
    kind: str,
    severities: tuple[float, ...],
    *,
    seed: int = SEED,
) -> list[dict]:
    digits = digit_batch(images)
    if not severities or len(targets) != len(digits):
        raise ValueError("The experiment needs labeled images and at least one severity.")
    clean = model.predict(digits)
    baseline = float(accuracy_score(targets, clean))
    results = []
    for severity in severities:
        predictions = model.predict(perturb(digits, kind, severity, seed=seed)) if severity else clean
        accuracy = float(accuracy_score(targets, predictions))
        results.append({
            "severity": severity,
            "accuracy": accuracy,
            "change_pp": 100 * (accuracy - baseline),
            "prediction_flip_rate": float(np.mean(predictions != clean)),
            "sample_count": len(digits),
        })
    return results
