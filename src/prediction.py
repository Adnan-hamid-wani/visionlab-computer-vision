"""Expose honest per-class outputs and a local occlusion explanation."""

from dataclasses import dataclass

import numpy as np
from sklearn.pipeline import Pipeline

from src.features import digit_batch


@dataclass(frozen=True)
class Prediction:
    label: int
    score_name: str
    ranked_scores: list[tuple[int, float]]


def _scores(model: Pipeline, digits: np.ndarray) -> tuple[np.ndarray, str]:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(digits), "Estimated probability"
    return model.decision_function(digits), "Decision score"


def predict_digit(model: Pipeline, image: np.ndarray) -> Prediction:
    digits = digit_batch(image)
    if len(digits) != 1:
        raise ValueError("Digit recognition takes one image at a time.")
    values, name = _scores(model, digits)
    ordered = np.argsort(-values[0], kind="stable")
    return Prediction(
        label=int(model.predict(digits)[0]),
        score_name=name,
        ranked_scores=[(int(model.classes_[i]), float(values[0, i])) for i in ordered],
    )


def occlusion_map(model: Pipeline, image: np.ndarray, label: int) -> np.ndarray:
    """Return score drops when each non-overlapping 2 × 2 patch is zeroed."""
    digit = digit_batch(image)
    if len(digit) != 1 or label not in model.classes_:
        raise ValueError("An occlusion map takes one digit and one model class.")
    position = int(np.flatnonzero(model.classes_ == label)[0])
    patches = [(row, column) for row in range(0, 8, 2) for column in range(0, 8, 2)]
    variants = np.repeat(digit, len(patches) + 1, axis=0)
    for index, (row, column) in enumerate(patches, start=1):
        variants[index, row : row + 2, column : column + 2] = 0
    values, _ = _scores(model, variants)
    return (values[0, position] - values[1:, position]).reshape(4, 4)
