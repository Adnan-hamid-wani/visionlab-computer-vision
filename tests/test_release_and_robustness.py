import shutil

import numpy as np
import pytest

from src.artifacts import ARTIFACT_DIR, MODEL_FILENAME, REPORT_FILENAME, ArtifactError, load_release
from src.data import LABELS, get_digits, split_indices
from src.prediction import occlusion_map, predict_digit
from src.robustness import experiment, perturb


@pytest.fixture(scope="module")
def release():
    return load_release()


def test_release_reproduces_saved_test_predictions(release):
    data = get_digits()
    _, expected_indices = split_indices(data.targets)
    held = release.report["held_out"]
    np.testing.assert_array_equal(release.test_indices, expected_indices)
    np.testing.assert_array_equal(data.targets[release.test_indices], held["actual"])
    predicted = release.model.predict(data.images[release.test_indices])
    np.testing.assert_array_equal(predicted, held["predicted"])
    assert tuple(release.model.classes_) == LABELS
    assert held["metrics"]["accuracy"] == np.mean(predicted == held["actual"])
    assert np.asarray(held["confusion_matrix"]).sum() == held["count"] == 360
    assert len(release.report["comparison"]) == 6


def test_missing_and_mismatched_artifacts(tmp_path):
    with pytest.raises(ArtifactError, match="missing"):
        load_release(tmp_path)
    shutil.copy(ARTIFACT_DIR / REPORT_FILENAME, tmp_path)
    (tmp_path / MODEL_FILENAME).write_bytes(b"wrong model")
    with pytest.raises(ArtifactError, match="different releases"):
        load_release(tmp_path)


def test_prediction_class_labels_scores_and_occlusion(release):
    image = get_digits().images[release.test_indices[0]]
    output = predict_digit(release.model, image)
    labels, scores = zip(*output.ranked_scores)
    assert set(labels) == set(LABELS)
    assert output.label == labels[0]
    assert np.isfinite(scores).all()
    assert list(scores) == sorted(scores, reverse=True)
    if hasattr(release.model, "predict_proba"):
        assert output.score_name == "Estimated probability"
        assert all(0 <= score <= 1 for score in scores)
        assert sum(scores) == pytest.approx(1)
    else:
        assert output.score_name == "Decision score"
    effects = occlusion_map(release.model, image, output.label)
    assert effects.shape == (4, 4)
    assert np.isfinite(effects).all()


@pytest.mark.parametrize(("kind", "severity"), [("noise", 3), ("blur", .75), ("rotation", 15)])
def test_perturbations_are_bounded_and_deterministic(kind, severity):
    samples = get_digits().images[:6]
    changed = perturb(samples, kind, severity)
    assert changed.shape == samples.shape
    assert changed.dtype == np.float32
    assert changed.min() >= 0 and changed.max() <= 16
    assert not np.array_equal(changed, samples)
    np.testing.assert_array_equal(changed, perturb(samples, kind, severity))
    np.testing.assert_array_equal(samples, perturb(samples, kind, 0))


def test_robustness_experiment_matches_clean_accuracy(release):
    data = get_digits()
    indices = release.test_indices
    levels = (0, 1, 3)
    results = experiment(release.model, data.images[indices], data.targets[indices], "noise", levels)
    assert [row["severity"] for row in results] == list(levels)
    assert all(row["sample_count"] == 360 for row in results)
    assert results[0]["accuracy"] == release.report["held_out"]["metrics"]["accuracy"]
    assert results[0]["change_pp"] == results[0]["prediction_flip_rate"] == 0
    for row in results:
        assert 0 <= row["accuracy"] <= 1
        assert 0 <= row["prediction_flip_rate"] <= 1
        assert row["change_pp"] == pytest.approx(100 * (row["accuracy"] - results[0]["accuracy"]))


def test_invalid_perturbation_is_rejected():
    with pytest.raises(ValueError, match="severity"):
        perturb(get_digits().images[:2], "rotation", 33)
