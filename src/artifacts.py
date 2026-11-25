"""Read the trained model and its matching held-out evaluation."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline

from src.data import LABELS

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_FILENAME = "digit_classifier.joblib"
REPORT_FILENAME = "evaluation.json"
SCHEMA_VERSION = 1


class ArtifactError(ValueError):
    """The application cannot use the available release artifacts."""


@dataclass(frozen=True)
class ModelRelease:
    model: Pipeline
    report: dict

    @property
    def test_indices(self) -> np.ndarray:
        return np.asarray(self.report["held_out"]["indices"], dtype=int)


def file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_release(directory: Path = ARTIFACT_DIR) -> ModelRelease:
    """Load only trusted repository-owned joblib artifacts."""
    model_path = directory / MODEL_FILENAME
    try:
        report = json.loads((directory / REPORT_FILENAME).read_text(encoding="utf-8"))
        if report["schema_version"] != SCHEMA_VERSION:
            raise ArtifactError("The evaluation file uses an unsupported format.")
        if report["versions"]["scikit-learn"] != sklearn.__version__:
            raise ArtifactError("The model requires the scikit-learn version in requirements.txt.")
        if report["model_sha256"] != file_digest(model_path):
            raise ArtifactError("The model and evaluation files are from different releases.")
        model = joblib.load(model_path)
        if not isinstance(model, Pipeline) or tuple(model.classes_) != LABELS:
            raise ArtifactError("The artifact does not contain a fitted ten-class digit pipeline.")
        if model.named_steps["features"].representation != report["selected"]["representation"]:
            raise ArtifactError("The evaluation file describes a different feature representation.")
        return ModelRelease(model, report)
    except ArtifactError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError, EOFError) as exc:
        raise ArtifactError("The saved model or evaluation file is missing or unreadable.") from exc
