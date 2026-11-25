"""Streamlit entry point for VisionLab."""

from pathlib import Path

import streamlit as st

from src.views import evaluation, overview, processing, recognition, robustness

st.set_page_config(page_title="VisionLab", page_icon="▦", layout="wide", initial_sidebar_state="auto")
st.html(Path(__file__).resolve().parent / "src" / "studio.css")

pages = [
    st.Page(overview, title="Overview", icon=":material/home:", default=True),
    st.Page(processing, title="Image Processing Lab", icon=":material/tune:", url_path="image-processing"),
    st.Page(recognition, title="Digit Recognition", icon=":material/center_focus_strong:", url_path="digit-recognition"),
    st.Page(evaluation, title="Model Evaluation", icon=":material/analytics:", url_path="model-evaluation"),
    st.Page(robustness, title="Robustness Lab", icon=":material/science:", url_path="robustness"),
]
current = st.navigation(pages, position="hidden")

with st.sidebar:
    st.html(
        '<div class="vl-brand"><div class="vl-brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></div>'
        '<div><div class="vl-brand-name">VisionLab</div><div class="vl-brand-label">Computer vision studio</div></div></div>'
        '<div class="vl-sidebar-label">Workspace</div>'
    )
    for page in pages:
        st.page_link(page, width="stretch")
    st.html(
        '<div class="vl-sidebar-note"><strong>Scikit-learn Digits</strong>'
        'A hands-on study of handwritten digit recognition.</div>'
    )

current.run()
