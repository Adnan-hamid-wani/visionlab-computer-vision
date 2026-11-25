"""Tune candidates on training folds, evaluate once, and save a model release."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from joblib import Memory
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from src.artifacts import ARTIFACT_DIR, MODEL_FILENAME, REPORT_FILENAME, SCHEMA_VERSION, file_digest
from src.data import SEED, TEST_SIZE, get_digits, split_indices
from src.evaluation import held_out_report
from src.features import DigitFeatures

CV_FOLDS = 5
SCORING = {
    "accuracy": "accuracy",
    "macro_precision": "precision_macro",
    "macro_recall": "recall_macro",
    "macro_f1": "f1_macro",
}


def _classifiers():
    return (
        ("Logistic regression", LogisticRegression(max_iter=2000, random_state=SEED), {
            "classifier__C": [0.1, 1.0, 10.0, 30.0],
        }),
        ("Support vector machine", SVC(kernel="rbf", break_ties=True, random_state=SEED), {
            "classifier__C": [1.0, 3.0, 10.0],
            "classifier__gamma": ["scale", "auto"],
        }),
        ("Random forest", RandomForestClassifier(n_estimators=160, random_state=SEED, n_jobs=1), {
            "classifier__max_features": ["sqrt", 0.5],
            "classifier__min_samples_leaf": [1, 2],
        }),
    )


def _search(images: np.ndarray, targets: np.ndarray, cache: Memory):
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    candidates = []
    for representation in ("pixels", "hog"):
        for name, classifier, grid in _classifiers():
            pipeline = Pipeline(
                [("features", DigitFeatures(representation)), ("classifier", classifier)],
                memory=cache,
            )
            search = GridSearchCV(
                pipeline,
                grid,
                scoring=SCORING,
                refit=False,
                cv=folds,
                n_jobs=1,
                error_score="raise",
            )
            search.fit(images, targets)
            results = search.cv_results_
            best = int(np.argmax(results["mean_test_macro_f1"]))
            params = results["params"][best]
            row = {
                "model": name,
                "representation": representation,
                "params": {key.split("__", 1)[1]: value for key, value in params.items()},
                **{f"cv_{metric}": float(results[f"mean_test_{metric}"][best]) for metric in SCORING},
                "cv_macro_f1_std": float(results["std_test_macro_f1"][best]),
            }
            candidates.append((row, pipeline.set_params(**params)))
            print(f"{name} / {representation}: CV macro F1 = {row['cv_macro_f1']:.4f}", flush=True)

    return sorted(candidates, key=lambda candidate: candidate[0]["cv_macro_f1"], reverse=True)


def train_release(directory: Path = ARTIFACT_DIR) -> dict:
    data = get_digits()
    train, test = split_indices(data.targets)
    with TemporaryDirectory(prefix="visionlab-cv-") as temp, threadpool_limits(limits=1):
        ranked = _search(data.images[train], data.targets[train], Memory(temp, verbose=0))
        selected, prototype = ranked[0]
        model = clone(prototype).set_params(memory=None)
        model.fit(data.images[train], data.targets[train])
        predictions = model.predict(data.images[test])

    report = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "sklearn.datasets.load_digits",
        "versions": {
            package: version(package)
            for package in ("numpy", "scipy", "scikit-learn", "scikit-image", "opencv-python-headless")
        },
        "protocol": {
            "random_seed": SEED,
            "test_fraction": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "train_count": len(train),
            "selection_metric": "macro_f1",
        },
        "selected": selected,
        "comparison": [row for row, _ in ranked],
        "held_out": held_out_report(test, data.targets[test], predictions),
    }

    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory, prefix=".release-") as temp:
        model_file = Path(temp) / MODEL_FILENAME
        joblib.dump(model, model_file, compress=3)
        report["model_sha256"] = file_digest(model_file)
        report_file = Path(temp) / REPORT_FILENAME
        report_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        model_file.replace(directory / MODEL_FILENAME)
        report_file.replace(directory / REPORT_FILENAME)

    metrics = report["held_out"]["metrics"]
    print(f"Selected {selected['model']} / {selected['representation']}.")
    print(f"Held-out results on {len(test)} images: {json.dumps(metrics)}")
    print(f"Saved model and evaluation to {directory}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args()
    train_release(args.artifact_dir)


if __name__ == "__main__":
    main()
