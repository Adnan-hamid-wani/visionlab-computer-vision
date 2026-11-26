"""The five VisionLab application views."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.artifacts import ModelRelease
from src.data import LABELS, SEED, get_digits, to_uint8
from src.features import hog_visualization
from src.prediction import occlusion_map, predict_digit
from src.robustness import PERTURBATIONS, experiment, perturb
from src.ui import (
    ACCENT,
    FEATURE_NAMES,
    active_release,
    digit_art,
    digit_gallery,
    image_input,
    metric_cards,
    page_title,
    plot,
    sample_picker,
    show_image,
)


def overview() -> None:
    release = active_release()
    data = get_digits()
    held_out = release.report["held_out"]
    selected = release.report["selected"]
    example = data.images[np.flatnonzero(data.targets == 7)[0]]
    st.html(
        '<section class="vl-hero"><div><div class="vl-kicker">Explainable computer vision</div>'
        '<h1>From pixels to<br>predictions.</h1><p>Explore how handwritten digits become model inputs, '
        'compare classifiers on real data, and see what changes when a digit is blurred, rotated, or noisy.</p>'
        f'</div>{digit_art(example, 7)}</section>'
    )
    metric_cards([
        ("Dataset images", f"{len(data.images):,}", "Scikit-learn Digits"),
        ("Digit classes", str(len(LABELS)), "Labels 0 through 9"),
        ("Image resolution", "8 × 8", "Grayscale intensity grid"),
        ("Held-out accuracy", f"{held_out['metrics']['accuracy']:.2%}", f"{held_out['count']} test images"),
    ])
    st.subheader("Ten digits, sixty-four pixels each")
    st.caption("One real example per class. Brighter pixels record stronger foreground intensity.")
    digit_gallery(data)
    st.subheader("Selected pipeline")
    st.markdown(
        f"**{selected['model']} · {FEATURE_NAMES[selected['representation']]}**\n\n"
        "Selected by mean macro F1 across five stratified training folds. "
        "The held-out score above comes from one final evaluation."
    )


def processing() -> None:
    page_title(
        "Preprocessing and features",
        "Image Processing Lab",
        "Follow a digit from a source image to the 8 × 8 intensity grid the classifier can consume.",
    )
    result = image_input("processing")
    if result is None:
        st.info("Choose a dataset digit or upload a single handwritten digit to inspect its processing stages.")
        return
    stages, label = result.stages, result.label
    st.subheader("Processing stages")
    panels = (
        ("Original", stages.original, "Decoded image or native dataset grid."),
        ("Grayscale", stages.grayscale, "Color channels become one intensity channel."),
        ("Resized", stages.resized, "Polarity and intensity prepared on a 64 × 64 canvas."),
        ("Denoised", stages.denoised, "Output of the selected filter. None copies the resized stage."),
        ("Threshold mask", stages.thresholded, f"Pixels above {stages.threshold_value:.0f} become foreground."),
        ("Model input", to_uint8(stages.processed), "Final 8 × 8 grid with intensities in [0, 16]."),
    )
    for offset in (0, 3):
        for column, (title, image, description) in zip(st.columns(3), panels[offset : offset + 3]):
            with column, st.container(border=True):
                show_image(image, title)
                st.caption(description)
    if label is None:
        orientation = "inverted dark ink" if stages.inverted else "kept light ink"
        st.caption(f"Foreground convention: the pipeline {orientation} to use bright strokes on a dark background.")
    if st.checkbox("Show HOG visualization", key="show_hog"):
        vector, drawing = hog_visualization(stages.processed)
        image = np.rint(255 * drawing / (drawing.max() or 1)).astype(np.uint8)
        drawing_col, detail_col = st.columns([1, 2])
        with drawing_col:
            show_image(image, "Gradient orientations")
        with detail_col:
            st.markdown(
                f"HOG summarizes edge directions in local cells. This **{len(vector)}-value descriptor** "
                "uses a 32 × 32 interpolation of the processed digit, nine orientation bins per cell, "
                "and contrast normalization over overlapping blocks."
            )


def recognition() -> None:
    release = active_release()
    page_title(
        "Inference and explanation",
        "Digit Recognition",
        "Inspect a prediction, compare the ten class scores, and measure how hiding parts of the digit affects the result.",
    )
    result = image_input("recognition", allow_drawing=True)
    if result is None:
        return
    stages, label = result.stages, result.label
    prediction = predict_digit(release.model, stages.processed)
    is_probability = prediction.score_name == "Estimated probability"

    image_col = result.prediction_panel
    if image_col is None:
        st.subheader("Prediction")
        image_col, score_col = st.columns([1, 2], gap="large")
    else:
        st.subheader("Class scores")
        score_col = st.container()
    with image_col, st.container(border=True):
        st.metric("Predicted digit", str(prediction.label))
        show_image(to_uint8(stages.processed), "Processed input for inference")
        st.caption(f"Actual label: **{label}**" if label is not None else "Actual label unavailable for this input.")
        st.caption(release.report["selected"]["model"])
    with score_col:
        ranks = prediction.ranked_scores
        top_three = " · ".join(
            f"**{digit}** ({value:.1%})" if is_probability else f"**{digit}** ({value:.3f})"
            for digit, value in ranks[:3]
        )
        st.markdown(f"Top three classes · {top_three}")
        fig = go.Figure(go.Bar(
            x=[value for _, value in ranks],
            y=[str(digit) for digit, _ in ranks],
            orientation="h",
            marker_color=[ACCENT if digit == prediction.label else "#B2A8E1" for digit, _ in ranks],
            hovertemplate="Class %{y}<br>%{x:.3f}<extra></extra>",
        ))
        fig.update_xaxes(title=prediction.score_name, tickformat=".0%" if is_probability else None)
        fig.update_yaxes(title="Digit", type="category", autorange="reversed")
        plot(fig, "recognition_scores", height=325)

    score_limit = (
        "These probabilities are model estimates. Calibration was not measured."
        if is_probability
        else "SVM decision scores rank the classes. Their values have no probability interpretation."
    )
    st.info(
        f"{score_limit} The classifier always chooses a digit, even for unfamiliar inputs. "
        "Drawings and uploads can differ from the dataset in stroke shape, framing, or lighting."
    )
    with st.expander("See which patches influence the prediction"):
        effects = occlusion_map(release.model, stages.processed, prediction.label)
        limit = max(0.001, float(np.max(np.abs(effects))))
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Processed input", "Score drop by patch"))
        fig.add_trace(go.Heatmap(
            z=stages.processed, colorscale=[[0, "#151422"], [1, "#FFFFFF"]],
            showscale=False, zmin=0, zmax=16, hovertemplate="Intensity %{z:.2f}<extra></extra>",
        ), row=1, col=1)
        fig.add_trace(go.Heatmap(
            z=effects, colorscale=[[0, "#4574AD"], [0.5, "#F6F3FC"], [1, "#7B3DCB"]],
            zmin=-limit, zmax=limit, colorbar=dict(title="Score drop"),
            hovertemplate="Score drop %{z:.3f}<extra></extra>",
        ), row=1, col=2)
        fig.update_yaxes(autorange="reversed", showticklabels=False)
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(scaleanchor="x", row=1, col=1)
        fig.update_yaxes(scaleanchor="x2", row=1, col=2)
        fig.update_layout(margin=dict(l=6, r=10, t=34, b=10), height=290)
        st.plotly_chart(fig, key="occlusion", config={"displayModeBar": False})
        st.caption(
            "Each cell shows the change in the chosen class score when its matching 2 × 2 patch is set to zero. "
            "Positive values mean hiding the patch lowered the score. This local test depends on the occlusion baseline."
        )


def evaluation() -> None:
    release = active_release()
    report = release.report
    held = report["held_out"]
    metrics = held["metrics"]
    page_title(
        "Model validation",
        "Model Evaluation",
        "Compare training-fold results, then inspect the selected pipeline’s final held-out performance.",
    )
    metric_cards([
        ("Accuracy", f"{metrics['accuracy']:.2%}", f"{held['count']} held-out images"),
        ("Macro precision", f"{metrics['macro_precision']:.2%}", "Across all 10 classes"),
        ("Macro recall", f"{metrics['macro_recall']:.2%}", "Across all 10 classes"),
        ("Macro F1", f"{metrics['macro_f1']:.2%}", "Across all 10 classes"),
    ])
    st.subheader("Cross-validation comparison")
    st.caption(
        f"Five stratified folds within {report['protocol']['train_count']:,} training images. "
        "Rows show the best parameters for each classifier and feature pair, ordered by mean macro F1."
    )
    rows = [{
        "Classifier": entry["model"],
        "Features": FEATURE_NAMES[entry["representation"]],
        "Accuracy": f"{entry['cv_accuracy']:.2%}",
        "Macro precision": f"{entry['cv_macro_precision']:.2%}",
        "Macro recall": f"{entry['cv_macro_recall']:.2%}",
        "Macro F1": f"{entry['cv_macro_f1']:.2%}",
        "F1 SD (pp)": f"{100 * entry['cv_macro_f1_std']:.2f}",
        "Tuned parameters": ", ".join(f"{key}={value}" for key, value in entry["params"].items()),
    } for entry in report["comparison"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, height="auto")
    st.caption("F1 SD is the standard deviation across folds, in percentage points.")

    st.subheader("Held-out results")
    test_chart, test_table = st.columns([1, 1], gap="large")
    with test_chart:
        st.markdown("**Confusion matrix**")
        matrix = np.asarray(held["confusion_matrix"])
        labels = [str(label) for label in LABELS]
        fig = go.Figure(go.Heatmap(
            z=matrix, x=labels, y=labels, zmin=0,
            colorscale=[[0, "#F0EDFC"], [.12, "#C7B9F5"], [1, "#997EEA"]],
            text=matrix, texttemplate="%{text}", textfont=dict(color="#18122d", size=12),
            hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count %{z}<extra></extra>",
            showscale=False,
        ))
        fig.update_xaxes(title="Predicted label", type="category")
        fig.update_yaxes(title="True label", type="category", autorange="reversed")
        plot(fig, "confusion")
    with test_table:
        st.markdown("**Classification report**")
        raw = held["classification_report"]
        classes = {str(label): raw[str(label)] for label in LABELS}
        classes.update({"Macro avg": raw["macro avg"], "Weighted avg": raw["weighted avg"]})
        table = pd.DataFrame.from_dict(classes, orient="index")
        table["support"] = table["support"].astype(int)
        table.index.name = "True class"
        st.dataframe(table, height=360, column_config={
            "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
            "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
            "f1-score": st.column_config.NumberColumn("F1", format="%.3f"),
            "support": st.column_config.NumberColumn("Support"),
        })
    with st.expander("How to read the metrics"):
        st.markdown(
            "- **Accuracy** is the share of all images classified correctly.\n"
            "- **Precision** is the share of predictions for a class that are correct.\n"
            "- **Recall** is the share of actual images of a class that the model finds.\n"
            "- **F1** is the harmonic mean of precision and recall.\n"
            "- **Macro** averages give every class equal weight. Support is the number of actual images per class."
        )
    _prediction_examples(release)


def _prediction_examples(release: ModelRelease) -> None:
    held = release.report["held_out"]
    outcomes = sorted(zip(held["indices"], held["actual"], held["predicted"]))
    st.subheader("Inspect test predictions")
    mode = st.radio("Prediction outcome", ["Incorrect", "Correct"], horizontal=True, key="test_outcome")
    examples = [outcome for outcome in outcomes if (outcome[1] == outcome[2]) == (mode == "Correct")]
    if not examples:
        st.info(f"There are no {mode.lower()} predictions in this evaluation.")
        return
    image_id, true, predicted = st.selectbox(
        "Held-out example", examples,
        format_func=lambda case: f"Sample {case[0]:04d} · actual {case[1]} · predicted {case[2]}",
        key=f"test_case_{mode}",
    )
    thumbnail, info = st.columns([1, 3])
    with thumbnail:
        show_image(to_uint8(get_digits().images[image_id]), f"Held-out sample {image_id:04d}")
    with info:
        st.markdown(f"**Actual label {true} · Predicted digit {predicted}**")
        outcome = "prediction" if len(examples) == 1 else "predictions"
        st.caption(f"{len(examples)} {mode.lower()} {outcome} among {held['count']} held-out images.")


@st.cache_data(show_spinner="Measuring accuracy on the held-out images…", max_entries=12)
def _cached_experiment(kind: str, model_digest: str, _release: ModelRelease) -> list[dict]:
    data = get_digits()
    indices = _release.test_indices
    return experiment(
        _release.model, data.images[indices], data.targets[indices], kind, PERTURBATIONS[kind]["levels"]
    )


def robustness() -> None:
    release = active_release()
    data = get_digits()
    page_title(
        "Sensitivity to image changes",
        "Robustness Lab",
        "Change a held-out image and measure how the same perturbation affects classification across the test split.",
    )
    with st.container(border=True):
        image_id = sample_picker(data, release.test_indices, "robust_sample")
        kind = st.selectbox("Perturbation", list(PERTURBATIONS), format_func=lambda key: PERTURBATIONS[key]["label"])
        spec = PERTURBATIONS[kind]
        severity = st.select_slider(
            f"Severity ({spec['unit']})", options=spec["levels"], value=spec["levels"][2], key=f"severity_{kind}"
        )
    clean = data.images[image_id]
    # Draw the same seeded noise slice as the corresponding full-split experiment.
    changed = perturb(data.images[release.test_indices], kind, severity)[
        np.flatnonzero(release.test_indices == image_id)[0]
    ]
    left, right = st.columns(2)
    for column, title, image in ((left, "Original", clean), (right, "Perturbed", changed)):
        with column, st.container(border=True):
            predicted = predict_digit(release.model, image).label
            show_image(to_uint8(image), title)
            st.markdown(f"**Predicted {predicted}** · Actual {data.targets[image_id]}")

    st.subheader("Held-out perturbation sweep")
    st.caption(
        f"Runs {spec['label'].lower()} at seven severities on all {len(release.test_indices)} held-out images. "
        "Level zero uses clean images."
    )
    if kind == "noise":
        st.caption(f"Gaussian noise uses seed {SEED} throughout the sweep.")
    run_key = f"run_sweep_{kind}"
    if st.button("Run experiment", type="primary", key=f"button_{kind}"):
        st.session_state[run_key] = True
    if st.session_state.get(run_key):
        sweep = pd.DataFrame(_cached_experiment(kind, release.report["model_sha256"], release))
        fig = go.Figure()
        fig.add_scatter(
            x=sweep["severity"], y=sweep["accuracy"], mode="lines+markers",
            name="Perturbed accuracy", line=dict(color=ACCENT, width=3),
            hovertemplate="Severity %{x}<br>Accuracy %{y:.2%}<extra></extra>",
        )
        fig.add_hline(y=float(sweep.iloc[0]["accuracy"]), line_dash="dot", line_color="#8B819F")
        fig.update_xaxes(title=f"Severity ({spec['unit']})")
        fig.update_yaxes(title="Accuracy", tickformat=".0%", range=[0, 1.035])
        plot(fig, "accuracy_sweep", height=315)
        st.dataframe(sweep, hide_index=True, height="auto", column_config={
            "severity": "Severity",
            "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
            "change_pp": st.column_config.NumberColumn("Change vs. clean (pp)", format="%+.2f"),
            "prediction_flip_rate": st.column_config.NumberColumn("Prediction flip rate", format="percent"),
            "sample_count": "Images",
        })
        st.caption("The flip rate counts any prediction that changed from its clean prediction, even if both were incorrect.")
    st.info(
        "This sensitivity experiment uses synthetic perturbations on one small benchmark. "
        "The final clean test report remains in Model Evaluation. The sweep cannot establish reliability on photographs."
    )
