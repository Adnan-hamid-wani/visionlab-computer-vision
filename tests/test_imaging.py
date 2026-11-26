from base64 import b64encode
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.data import get_digits
from src.imaging import (
    DRAWING_PREFIX,
    DRAWING_SIZE,
    MAX_DRAWING_LENGTH,
    MAX_IMAGE_SIDE,
    MAX_UPLOAD_BYTES,
    PreprocessOptions,
    decode_upload,
    preprocess,
    preprocess_drawing,
)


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


def canvas_value(image: Image.Image, format: str = "PNG") -> str:
    return DRAWING_PREFIX + b64encode(encoded(image, format)).decode("ascii")


def test_drawing_uses_the_shared_preprocessing_pipeline():
    image = Image.new("RGBA", (DRAWING_SIZE, DRAWING_SIZE))
    ImageDraw.Draw(image).line([(90, 75), (125, 48), (125, 200)], fill=(33, 26, 56, 255), width=20)
    stages = preprocess_drawing(canvas_value(image))
    expected = preprocess(decode_upload(encoded(image, "PNG")), PreprocessOptions(polarity="dark"))
    assert stages.inverted
    assert stages.processed.shape == (8, 8)
    assert 0 < stages.processed.max() <= 16
    np.testing.assert_array_equal(stages.processed, expected.processed)


@pytest.mark.parametrize("payload", ["other", DRAWING_PREFIX + "invalid!", "x" * (MAX_DRAWING_LENGTH + 1)])
def test_invalid_canvas_values_are_rejected(payload):
    with pytest.raises(ValueError, match="drawing could not be read"):
        preprocess_drawing(payload)


def test_drawing_rejects_incorrect_format_dimensions_and_blank_canvas():
    image = Image.new("RGB", (DRAWING_SIZE, DRAWING_SIZE), "white")
    with pytest.raises(ValueError, match="drawing could not be read"):
        preprocess_drawing(canvas_value(image, "JPEG"))
    with pytest.raises(ValueError, match="unexpected size"):
        preprocess_drawing(canvas_value(Image.new("RGB", (128, 128))))
    with pytest.raises(ValueError, match="Too little contrast"):
        preprocess_drawing(canvas_value(image))
