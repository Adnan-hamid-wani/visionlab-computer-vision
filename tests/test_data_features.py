import numpy as np
import pytest

from src.data import LABELS, get_digits, split_indices, to_uint8
from src.features import DigitFeatures, hog_visualization


def test_digits_and_stratified_split():
    data = get_digits()
    assert data.images.shape == (1797, 8, 8)
    assert (data.images.min(), data.images.max()) == (0, 16)
    assert tuple(np.unique(data.targets)) == LABELS
    assert not data.images.flags.writeable

    train, test = split_indices(data.targets)
    train_again, test_again = split_indices(data.targets)
    np.testing.assert_array_equal(train, train_again)
    np.testing.assert_array_equal(test, test_again)
    assert (len(train), len(test)) == (1437, 360)
    assert not np.intersect1d(train, test).size
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(1797))
    assert np.max(np.abs(np.bincount(data.targets[test]) / 360 - np.bincount(data.targets) / 1797)) < 0.005


def test_pixel_normalization():
    image = np.tile(np.linspace(0, 16, 8), (8, 1))
    features = DigitFeatures().fit_transform(image)
    assert features.shape == (1, 64)
    np.testing.assert_allclose(features[0], image.ravel() / 16)
    np.testing.assert_array_equal(to_uint8(np.array([0, 8, 16])), [0, 128, 255])


def test_hog_matches_visualization():
    images = get_digits().images[:2]
    features = DigitFeatures("hog").fit_transform(images)
    descriptor, graphic = hog_visualization(images[0])
    assert features.shape == (2, 324)
    assert graphic.shape == (32, 32)
    assert np.isfinite(graphic).all() and graphic.max() > 0
    np.testing.assert_allclose(features[0], descriptor)
    assert not np.allclose(features[0], features[1])


@pytest.mark.parametrize("bad", [np.zeros((4, 4)), np.full((8, 8), np.nan), np.full((8, 8), 17)])
def test_invalid_digit_inputs(bad):
    with pytest.raises(ValueError, match="8 × 8|finite"):
        DigitFeatures().fit_transform(bad)
