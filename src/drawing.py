"""Mount the drawing pad and prepare its submitted image."""

from pathlib import Path

import streamlit as st

from src.imaging import DRAWING_SIZE, ImageStages, preprocess_drawing

_assets = Path(__file__).resolve().parent
_pad = st.components.v2.component(
    "visionlab_digit_pad",
    html=f"""
        <div class="digit-pad">
            <canvas width="{DRAWING_SIZE}" height="{DRAWING_SIZE}" aria-label="Digit drawing area">
                Your browser does not support the drawing pad.
            </canvas>
            <div class="pad-actions">
                <button class="predict" type="button" disabled>Predict digit</button>
                <button class="clear" type="button" disabled>Clear</button>
            </div>
            <p class="pad-status" role="status"></p>
        </div>
    """,
    css=(_assets / "drawing_pad.css").read_text(encoding="utf-8"),
    js=(_assets / "drawing_pad.js").read_text(encoding="utf-8"),
)


def drawing_input(key: str) -> ImageStages | None:
    st.caption("Draw one digit with a mouse, stylus, or finger, then select Predict digit.")
    previous = st.session_state.get(key, {}).get("png")
    result = _pad(key=key, data={"png": previous}, on_png_change=lambda: None)
    if result.png is None:
        return None
    try:
        return preprocess_drawing(result.png)
    except ValueError as exc:
        st.error(str(exc))
        return None
