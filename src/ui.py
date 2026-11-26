"""Streamlit presentation helpers shared by the five studio sections."""

from base64 import b64encode
from dataclasses import dataclass
from html import escape
from io import BytesIO

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from streamlit.delta_generator import DeltaGenerator

from src.artifacts import ArtifactError, ModelRelease, load_release
from src.data import LABELS, DigitDataset, get_digits, to_uint8
from src.drawing import drawing_input
from src.imaging import ImageStages, PreprocessOptions, decode_upload, preprocess

FEATURE_NAMES = {"pixels": "Raw pixels", "hog": "HOG"}
ACCENT = "#7058E8"
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


@dataclass(frozen=True)
class SelectedImage:
    stages: ImageStages
    label: int | None
    prediction_panel: DeltaGenerator | None = None


@st.cache_resource(show_spinner="Loading the trained VisionLab model…")
def _cached_release() -> ModelRelease:
    return load_release()


def active_release() -> ModelRelease:
    try:
        return _cached_release()
    except ArtifactError as exc:
        st.error(str(exc))
        st.markdown("Restore both files in `models/` or regenerate them with `python -m src.train`.")
        st.stop()


def page_title(kicker: str, title: str, summary: str) -> None:
    st.html(
        f'<div class="vl-page"><div class="vl-kicker">{escape(kicker)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(summary)}</p></div>'
    )


def metric_cards(items: list[tuple[str, str, str]]) -> None:
    cards = "".join(
        f'<div class="vl-metric"><span>{escape(label)}</span><strong>{escape(value)}</strong>'
        f'<small>{escape(note)}</small></div>'
        for label, value, note in items
    )
    st.html(f'<div class="vl-metrics">{cards}</div>')


def digit_gallery(data: DigitDataset) -> None:
    cards = []
    for label in LABELS:
        idx = np.flatnonzero(data.targets == label)[0]
        image = Image.fromarray(to_uint8(data.images[idx])).resize((80, 80), Image.Resampling.NEAREST)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        source = b64encode(buffer.getvalue()).decode("ascii")
        cards.append(
            f'<figure><img src="data:image/png;base64,{source}" alt="Handwritten digit {label}">'
            f'<figcaption>{label}</figcaption></figure>'
        )
    st.html(f'<div class="vl-gallery">{"".join(cards)}</div>')


def digit_art(image: np.ndarray, label: int) -> str:
    """Build the overview's large pixel grid from a real dataset sample."""
    cells = "".join(
        f'<span style="background:rgb({57 + round(156 * v)},'
        f'{45 + round(140 * v)},{88 + round(165 * v)})"></span>'
        for v in image.ravel() / 16
    )
    return (
        f'<div class="vl-hero-art" role="img" aria-label="Intensity grid for a handwritten {label}">'
        f'<div class="vl-art-label"><strong>DIGIT {label}</strong><span>8 × 8 GRID</span></div>'
        f'<div class="vl-pixels">{cells}</div>'
        '<div class="vl-art-legend"><span>0</span><span class="vl-intensity-bar"></span>'
        '<span>16</span></div></div>'
    )


def sample_picker(data: DigitDataset, eligible: np.ndarray, key: str) -> int:
    class_col, image_col = st.columns([1, 2])
    with class_col:
        label = st.selectbox("True digit", LABELS, key=f"{key}_label")
    matching = np.sort(eligible[data.targets[eligible] == label])
    with image_col:
        return st.selectbox(
            "Dataset sample", matching.tolist(), format_func=lambda index: f"Sample {index:04d}",
            key=f"{key}_sample_{label}",
        )


def _controls(upload: bool, key: str) -> PreprocessOptions:
    with st.expander("Preprocessing settings", expanded=False):
        first, second, third = st.columns(3)
        polarity = "auto"
        with first:
            if upload:
                choice = st.selectbox("Digit polarity", ["Auto", "Dark ink", "Light ink"], key=f"{key}_pol")
                polarity = {"Auto": "auto", "Dark ink": "dark", "Light ink": "light"}[choice]
            center = st.checkbox("Center foreground", value=upload, key=f"{key}_center")
        with second:
            threshold = st.selectbox("Threshold", ["Otsu", "Manual"], key=f"{key}_method").lower()
            cutoff = 96
            if threshold == "manual":
                cutoff = st.slider("Threshold level", 0, 255, 96, key=f"{key}_cutoff")
            mask = st.checkbox("Apply threshold mask", value=upload, key=f"{key}_mask")
        with third:
            denoise = st.selectbox("Denoising", ["None", "Gaussian", "Median"], key=f"{key}_denoise").lower()
            strength = 1
            if denoise != "none":
                strength = st.slider("Kernel radius", 1, 3, 1, key=f"{key}_strength")
        if not upload:
            st.caption("The defaults preserve the original 8 × 8 dataset sample for inference.")
    return PreprocessOptions(polarity, threshold, cutoff, denoise, strength, center, mask)


def image_input(key: str, *, allow_drawing: bool = False) -> SelectedImage | None:
    with st.container(border=True):
        sources = ["Dataset sample", "Upload image"]
        if allow_drawing:
            sources.append("Draw a digit")
        source = st.radio("Image source", sources, horizontal=True, key=f"{key}_source")
        if source == "Draw a digit":
            pad, panel = st.columns([1, 2], gap="large")
            with pad:
                stages = drawing_input(f"{key}_drawing")
            if stages is None:
                panel.info("Draw one large digit for a clearer 8 × 8 model input.")
                return None
            return SelectedImage(stages, None, panel)
        is_upload = source == "Upload image"
        selected = None
        if is_upload:
            uploaded = st.file_uploader(
                "Upload one handwritten digit", type=["png", "jpeg", "jpg", "webp"], key=f"{key}_upload",
            )
            st.caption("PNG, JPEG or WebP · Up to 5 MB and 2048 × 2048 px · Use a plain background.")
        else:
            data = get_digits()
            selected = sample_picker(data, np.arange(len(data.images)), key)
        options = _controls(is_upload, f"{key}_{source}")
        if is_upload and uploaded is None:
            return None
        try:
            image = decode_upload(uploaded.getvalue()) if is_upload else data.images[selected]
            stages = preprocess(image, options, dataset_sample=not is_upload)
        except ValueError as exc:
            st.error(str(exc))
            return None
    return SelectedImage(stages, None if is_upload else int(data.targets[selected]))


def show_image(image: np.ndarray, caption: str, *, width: int = 176) -> None:
    if image.ndim == 2 and max(image.shape) <= 64:
        scale = max(1, width // max(image.shape))
        size = (image.shape[1] * scale, image.shape[0] * scale)
        image = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    st.image(image, caption=caption, width=width, clamp=True)


def plot(fig: go.Figure, key: str, height: int = 360) -> None:
    fig.update_layout(height=height, margin=dict(l=6, r=12, t=12, b=10))
    st.plotly_chart(fig, key=key, config=PLOT_CONFIG)
