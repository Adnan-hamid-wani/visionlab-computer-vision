"""Validate images and convert them to the model's 8 × 8 input format."""

from base64 import b64decode
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.data import PIXEL_MAX, to_uint8
from src.features import digit_batch

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_SIDE = 2048
SUPPORTED_FORMATS = {"PNG", "JPEG", "WEBP"}
WORK_SIZE = 64
DRAWING_SIZE = 256
DRAWING_PREFIX = "data:image/png;base64,"
MAX_DRAWING_LENGTH = 384 * 1024


@dataclass(frozen=True)
class PreprocessOptions:
    polarity: str = "auto"
    threshold: str = "otsu"
    threshold_value: int = 96
    denoise: str = "none"
    strength: int = 1
    center: bool = True
    apply_mask: bool = True


@dataclass(frozen=True)
class ImageStages:
    original: np.ndarray
    grayscale: np.ndarray
    resized: np.ndarray
    denoised: np.ndarray
    thresholded: np.ndarray
    processed: np.ndarray
    inverted: bool
    threshold_value: float


def decode_upload(content: bytes) -> np.ndarray:
    """Decode an actual PNG, JPEG or WebP image into RGB after validation."""
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Choose an image between 1 byte and 5 MB.")

    try:
        with Image.open(BytesIO(content), formats=sorted(SUPPORTED_FORMATS)) as image:
            if max(image.size) > MAX_IMAGE_SIDE:
                raise ValueError(f"Image width and height must be at most {MAX_IMAGE_SIDE} pixels.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Choose a single-frame image.")
            oriented = ImageOps.exif_transpose(image)
            rgba = oriented.convert("RGBA")
            alpha = np.asarray(rgba.getchannel("A"))
            if alpha.min() < 255:
                visible = alpha >= 128
                if not visible.any():
                    raise ValueError("The image has no opaque foreground.")
                brightness = np.asarray(rgba.convert("L"))[visible]
                background = 0 if np.median(brightness) >= 128 else 255
                canvas = Image.new("RGBA", rgba.size, (background, background, background, 255))
                rgba = Image.alpha_composite(canvas, rgba)
            return np.array(rgba.convert("RGB"))
    except Image.DecompressionBombError as exc:
        raise ValueError("Image dimensions exceed the supported limits.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("The file could not be decoded as PNG, JPEG or WebP.") from exc


def preprocess_drawing(value: str) -> ImageStages:
    """Validate a submitted canvas PNG and prepare its dark ink for inference."""
    invalid = "The drawing could not be read. Clear the pad and draw again."
    if not isinstance(value, str) or len(value) > MAX_DRAWING_LENGTH or not value.startswith(DRAWING_PREFIX):
        raise ValueError(invalid)

    try:
        content = b64decode(value[len(DRAWING_PREFIX):], validate=True)
    except ValueError as exc:
        raise ValueError(invalid) from exc
    if not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(invalid)

    image = decode_upload(content)
    if image.shape != (DRAWING_SIZE, DRAWING_SIZE, 3):
        raise ValueError("The drawing has an unexpected size. Clear the pad and draw again.")
    return preprocess(image, PreprocessOptions(polarity="dark"))


def _border(image: np.ndarray) -> np.ndarray:
    return np.concatenate((image[0], image[-1], image[1:-1, 0], image[1:-1, -1]))


def _letterbox(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape
    scale = size / max(height, width)
    resized = cv2.resize(
        image, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas = np.zeros((size, size), dtype=np.uint8)
    top = (size - resized.shape[0]) // 2
    left = (size - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return canvas


def _remove_background(image: np.ndarray, background: float) -> np.ndarray:
    image = image.astype(np.float32)
    high = float(np.max(image))
    if high - background < 8:
        raise ValueError("Too little contrast to isolate a digit. Try a clear image or change polarity.")
    return np.rint(np.clip((image - background) / (high - background), 0, 1) * 255).astype(np.uint8)


def _denoise(image: np.ndarray, options: PreprocessOptions) -> np.ndarray:
    if options.denoise == "none":
        return image.copy()
    kernel = 2 * options.strength + 1
    if options.denoise == "gaussian":
        return cv2.GaussianBlur(image, (kernel, kernel), 0)
    return cv2.medianBlur(image, kernel)


def _center(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    bounds = cv2.boundingRect(mask)
    x, y, width, height = bounds
    if width == 0 or height == 0:
        raise ValueError("No foreground was found. Try lowering the threshold or changing polarity.")
    # Reserve a small margin while retaining the digit's aspect ratio.
    digit = _letterbox(image[y : y + height, x : x + width], WORK_SIZE - 8)
    digit = cv2.copyMakeBorder(digit, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    moments = cv2.moments(digit)
    if moments["m00"] == 0:
        raise ValueError("No visible digit remains after centering.")
    x, y, width, height = cv2.boundingRect(digit)
    dx = float(np.clip((WORK_SIZE - 1) / 2 - moments["m10"] / moments["m00"], -x, WORK_SIZE - x - width))
    dy = float(np.clip((WORK_SIZE - 1) / 2 - moments["m01"] / moments["m00"], -y, WORK_SIZE - y - height))
    matrix = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    return cv2.warpAffine(digit, matrix, (WORK_SIZE, WORK_SIZE))


def preprocess(
    image: np.ndarray,
    options: PreprocessOptions,
    *,
    dataset_sample: bool = False,
) -> ImageStages:
    """Return inspection stages and one finite [0, 16] model grid."""
    if options.polarity not in {"auto", "dark", "light"}:
        raise ValueError("Invalid foreground polarity.")
    if options.threshold not in {"otsu", "manual"} or not 0 <= options.threshold_value <= 255:
        raise ValueError("Invalid threshold settings.")
    if options.denoise not in {"none", "gaussian", "median"} or not 1 <= options.strength <= 3:
        raise ValueError("Invalid denoising settings.")

    if dataset_sample:
        batch = digit_batch(image)
        if len(batch) != 1:
            raise ValueError("Preprocessing takes one image at a time.")
        raw = batch[0]
        original = grayscale = to_uint8(raw)
        inverted = False
        canonical = grayscale
    else:
        original = np.asarray(image)
        if original.dtype != np.uint8 or original.ndim != 3 or original.shape[-1] != 3 or not original.size:
            raise ValueError("Expected a decoded 8-bit RGB image.")
        grayscale = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
        inverted = options.polarity == "dark" or (
            options.polarity == "auto" and np.median(_border(grayscale)) >= 128
        )
        oriented = 255 - grayscale if inverted else grayscale
        canonical = _remove_background(oriented, float(np.median(_border(oriented))))

    resized = _letterbox(canonical, WORK_SIZE)
    denoised = _denoise(resized, options)
    method = cv2.THRESH_BINARY | cv2.THRESH_OTSU if options.threshold == "otsu" else cv2.THRESH_BINARY
    level, mask = cv2.threshold(denoised, options.threshold_value, 255, method)
    digit = cv2.bitwise_and(denoised, denoised, mask=mask) if options.apply_mask else denoised
    if options.center:
        digit = _center(digit, mask)
    if dataset_sample and options.denoise == "none" and not options.apply_mask and not options.center:
        processed = raw.copy()
    else:
        averaged = cv2.resize(digit.astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA)
        processed = averaged * (PIXEL_MAX / 255)
    if not np.any(processed):
        raise ValueError("No visible foreground remains. Adjust the threshold, polarity or denoising.")
    return ImageStages(original, grayscale, resized, denoised, mask, processed, inverted, level)
