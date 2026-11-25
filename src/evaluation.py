"""Measure classification on the one untouched, labeled test split."""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data import LABELS


def held_out_report(
    indices: np.ndarray, actual: np.ndarray, predicted: np.ndarray
) -> dict:
    by_class = classification_report(
        actual, predicted, labels=list(LABELS), output_dict=True, zero_division=0
    )
    macro = by_class["macro avg"]
    return {
        "count": len(indices),
        "indices": indices.tolist(),
        "actual": actual.tolist(),
        "predicted": predicted.tolist(),
        "metrics": {
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_precision": float(macro["precision"]),
            "macro_recall": float(macro["recall"]),
            "macro_f1": float(macro["f1-score"]),
        },
        "classification_report": by_class,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=list(LABELS)).tolist(),
    }
