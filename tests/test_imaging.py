from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.data import get_digits
from src.imaging import MAX_IMAGE_SIDE, MAX_UPLOAD_BYTES, PreprocessOptions, decode_upload, preprocess


def encoded(image: Image.Image, format: str) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=format)
    return buffer.getvalue()


def stroke_image() -> np.ndarray:
    pixels = np.full((96, 64, 3), 255, dtype=np.uint8)
    pixels[10:74, 35:43] = 10
    pixels[14:23, 25:43] = 25
    return pixels


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP"])
def test_supported_upload_formats(format):
    image = Image.fromarray(stroke_image())
    result = decode_upload(encoded(image, format))
    assert result.shape == (96, 64, 3)
    assert result.dtype == np.uint8


@pytest.mark.parametrize("content", [b"", b"malformed png", b"\x89PNG\r\n\x1a\npartial", b"x" * (MAX_UPLOAD_BYTES + 1)])
def test_malformed_or_oversize_upload(content):
    with pytest.raises(ValueError, match="could not be decoded|5 MB"):
        decode_upload(content)


def test_upload_dimension_and_format_limits():
    with pytest.raises(ValueError, match="2048"):
        decode_upload(encoded(Image.new("RGB", (MAX_IMAGE_SIDE + 1, 4)), "PNG"))
    with pytest.raises(ValueError, match="could not be decoded"):
        decode_upload(encoded(Image.new("RGB", (20, 20)), "GIF"))


@pytest.mark.parametrize("ink", [0, 255])
def test_transparent_upload_keeps_opaque_digit(ink):
    array = np.zeros((32, 32, 4), dtype=np.uint8)
    array[7:27, 14:17] = (ink, ink, ink, 255)
    stages = preprocess(decode_upload(encoded(Image.fromarray(array), "PNG")), PreprocessOptions())
    assert stages.inverted == (ink == 0)
    assert stages.processed.max() > 0


def test_upload_inversion_normalization_and_determinism():
    pixels = stroke_image()
    options = PreprocessOptions(denoise="gaussian")
    dark_ink = preprocess(pixels, options)
    light_ink = preprocess(255 - pixels, options)
    assert dark_ink.inverted and not light_ink.inverted
    assert dark_ink.processed.shape == (8, 8)
    assert 0 <= dark_ink.processed.min() < dark_ink.processed.max() <= 16
    assert dark_ink.denoised.shape == (64, 64)
    assert set(np.unique(dark_ink.thresholded)) == {0, 255}
    np.testing.assert_array_equal(dark_ink.processed, light_ink.processed)
    np.testing.assert_array_equal(dark_ink.processed, preprocess(pixels, options).processed)


def test_dataset_defaults_preserve_the_original_values():
    image = get_digits().images[1]
    options = PreprocessOptions(center=False, apply_mask=False)
    stages = preprocess(image, options, dataset_sample=True)
    np.testing.assert_array_equal(stages.processed, image)


def test_blank_image_and_strict_threshold_surface_errors():
    with pytest.raises(ValueError, match="Too little contrast"):
        preprocess(np.full((24, 24, 3), 255, dtype=np.uint8), PreprocessOptions())
    with pytest.raises(ValueError, match="No foreground"):
        preprocess(stroke_image(), PreprocessOptions(threshold="manual", threshold_value=255))


def test_wrong_array_and_options_are_rejected():
    with pytest.raises(ValueError, match="RGB"):
        preprocess(np.zeros((24, 24), dtype=np.uint8), PreprocessOptions())
    with pytest.raises(ValueError, match="denoising"):
        preprocess(stroke_image(), PreprocessOptions(denoise="median", strength=10))
