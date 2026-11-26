# VisionLab

**Explainable Handwritten Digit Recognition & Image Processing Studio**

An interactive computer vision portfolio project built around a simple question. How do 64 pixel intensities become a digit prediction, and what happens when those intensities change? VisionLab puts preprocessing, supervised learning, error analysis, and robustness in one Streamlit application. It runs on CPU with a saved scikit-learn pipeline.

**Live demo** · _Streamlit URL to be added after deployment_

![VisionLab overview with its dataset gallery, held-out accuracy and a pixel grid for digit seven](docs/images/overview.png)

## What you can explore

| Section | What you can do |
| --- | --- |
| **Overview** | See real samples from every class, the selected pipeline, and the final test accuracy. |
| **Image Processing Lab** | Follow a sample or upload through grayscale conversion, aspect-preserving resizing, denoising, thresholding, and an 8 × 8 model input. Inspect a HOG descriptor and change the preprocessing settings. |
| **Digit Recognition** | Draw a digit with a mouse, stylus, or finger, upload an image, or pick a dataset example. View the prediction, its top-ranked classes, and a patch occlusion map. |
| **Model Evaluation** | Compare six classifier and feature combinations by cross-validation. Inspect the winner’s confusion matrix, per-class report, and correct and incorrect held-out predictions. |
| **Robustness Lab** | Add Gaussian noise, apply Gaussian blur, or rotate a held-out image. Run the same perturbation at seven levels across the full test split. |

| Digit Recognition | Model Evaluation |
| --- | --- |
| ![Drawing pad with a handwritten 7, its prediction, and the 8 × 8 model input](docs/images/recognition.png) | ![Model Evaluation showing cross-validation metrics, a confusion matrix and a per-class report](docs/images/evaluation.png) |

The display typeface is Peter Wiegel’s 5by7. [Typeface and original download](https://www.peter-wiegel.de/5by7.html) · [SIL Open Font License](static/5by7-LICENSE.txt).

For a quick demo, open **Digit Recognition → Draw a digit**, write one large digit, and select **Predict digit**. Use **Clear** to try again. The app shows the 8 × 8 version it sent to the model. Accuracy on drawings remains unmeasured.

## Dataset and attribution

VisionLab uses [`sklearn.datasets.load_digits()`](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html), which bundles 1,797 handwritten digits labeled 0 through 9. Each image is an 8 × 8 grayscale grid with integer intensities from 0 through 16. The bundled arrays correspond to the test subset of the source UCI benchmark. VisionLab makes its own training and held-out split inside those 1,797 images.

The original study collected samples from 43 writers across its training and test subsets. Its preprocessing summarized each 4 × 4 region of a normalized 32 × 32 bitmap into an ink count. The scikit-learn interface provides images and labels, with no writer IDs for a writer-grouped split. [Scikit-learn dataset description](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/datasets/descr/digits.rst).

Credit to Ethem Alpaydin and Cenk Kaynak (1998), *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository. UCI lists the dataset under Creative Commons Attribution 4.0. Example images, visualizations and model artifacts in this repository are derived from that benchmark. The MIT license covers the original project code. [UCI dataset](https://doi.org/10.24432/C50P49) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Architecture

```text
app.py                        Streamlit navigation and entry point
src/
  data.py                     Bundled dataset and deterministic split
  imaging.py                  Upload validation and image processing stages
  drawing.py, drawing_pad.*   Browser drawing pad for mouse, stylus, and touch
  features.py                 Pipeline transformer for pixels and HOG
  train.py                    Stratified model selection and release generation
  evaluation.py               Metrics and prediction records
  artifacts.py                Saved pipeline and report loading
  prediction.py               Ranked outputs and occlusion map
  robustness.py               Seeded perturbations and accuracy sweeps
  ui.py, views.py, studio.css  Shared UI and the five application sections
models/                       Trained pipeline and measured evaluation JSON
notebooks/                    Executable exploration and model development walkthrough
tests/                        Automated checks for data, preprocessing and inference
```

For training, the native digit grid enters a scikit-learn `Pipeline` containing the feature transformer and classifier. For drawings and uploads, OpenCV and Pillow first prepare the image on a 64 × 64 canvas and average it down to the same 8 × 8 input format. All inputs then use the fitted pipeline. Streamlit caches the loaded release and runs inference without training. The included Joblib file is under 1 MB.

## Model development and measured results

A stratified 80/20 split with seed 42 holds back **360** images and leaves **1,437** for model development. Five shuffled stratified folds on the training portion tune Logistic Regression, an RBF SVM, and Random Forest for both representations. Raw pixels give 64 intensities scaled to [0, 1]. HOG gives 324 gradient features after bilinear interpolation to 32 × 32. The interpolation smooths the working grid for gradient extraction while preserving the source image’s limited detail.

| Classifier | Features | Mean CV accuracy | Mean CV macro F1 | F1 SD (pp) |
| --- | --- | ---: | ---: | ---: |
| RBF SVM | HOG | 99.17% | **99.17%** | 0.35 |
| RBF SVM | Raw pixels | 98.96% | 98.95% | 0.30 |
| Logistic Regression | HOG | 98.26% | 98.26% | 0.85 |
| Random Forest | HOG | 97.70% | 97.70% | 1.17 |
| Random Forest | Raw pixels | 97.36% | 97.34% | 0.97 |
| Logistic Regression | Raw pixels | 96.80% | 96.80% | 0.73 |

The highest mean CV macro F1 selected **HOG + RBF SVM** with `C=3.0` and `gamma="scale"`. The release refits it on all training images, then evaluates it on the held-out images. The SVM exposes decision scores for ranking classes.

| Final held-out metric | Result |
| --- | ---: |
| Accuracy | **99.72%** (359 / 360) |
| Macro precision | 99.73% |
| Macro recall | 99.72% |
| Macro F1 | 99.72% |

The only held-out mistake was dataset index **69**, a 9 classified as 4. The [evaluation artifact](models/evaluation.json) contains the split indices, all final predictions, the confusion matrix, the classification report, software versions, and the model checksum. The [notebook](notebooks/digits_model_development.ipynb) explores training examples and reads the matching release report.

### Robustness experiment

The clean evaluation above stays fixed. Separate synthetic sweeps on its 360 images measured **91.11%** accuracy with Gaussian noise at σ=3 intensity units, **80.28%** with Gaussian blur at σ=0.75 pixels, and **91.39%** with a 15° counterclockwise rotation. Each transformation was applied independently to the clean input. These values measure sensitivity to specific settings on this split.

## Run locally

Use Python 3.12.

```bash
git clone https://github.com/Adnan-hamid-wani/visionlab-computer-vision.git
cd visionlab-computer-vision
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`. On Windows PowerShell, use `.venv\Scripts\Activate.ps1` to activate the environment. Light is the default theme. Use Streamlit’s **Settings → Theme** menu to switch to dark.

### Rebuild and test

```bash
python -m pip install -r requirements-dev.txt
python -m src.train
python -m pytest -q
python -m jupyterlab
```

Training regenerates both files in `models/`. To keep the checkout’s release intact during a comparison, run `python -m src.train --artifact-dir /tmp/visionlab-rebuild`. Joblib files can execute code when loaded. Use the repository’s trusted artifact or regenerate it locally.

## GitHub and Streamlit Community Cloud

After making a change locally, commit the changed files and push to the existing GitHub remote.

```bash
git status --short
git add app.py src static tests notebooks models docs .streamlit README.md PROJECT_EXPLANATION.md INTERVIEW_PREPARATION.md requirements.txt requirements-dev.txt LICENSE .gitignore
git commit -m "Update VisionLab"
git push origin main
```

1. Sign in to Streamlit Community Cloud and connect your GitHub account.
2. Choose **Create app**, then **Deploy a public app from GitHub**.
3. Select `Adnan-hamid-wani/visionlab-computer-vision`, branch `main`, and main file path `app.py`.
4. In **Advanced settings**, choose **Python 3.12** or **Python 3.14**. The app uses prebuilt packages from `requirements.txt` and the committed model artifacts. Use Python 3.12 to reproduce the original training environment.
5. Deploy and open the resulting app. Check the overview accuracy and run a prediction. Replace the live demo placeholder above with the generated URL after verifying it. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

Community Cloud rebuilds an existing deployment when `requirements.txt` changes. If the previous dependency error remains visible, open **Manage app** and choose **Reboot app** from the overflow menu to retry the build. [Reboot an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app).

## Limitations and future work

- **Uploads differ from the benchmark.** Use a single digit on a plain contrasting background. Auto polarity uses border brightness and can misread shadows, clipped digits, and clutter. Transparent uploads use a contrasting flat background inferred from the visible pixels. Try manual polarity when auto detection is wrong.
- **A ten-class prediction has limited meaning for unfamiliar inputs.** The model always returns one of 0–9. SVM decision scores rank classes and carry no probability calibration. A future version could use additional validation data for calibration and abstention.
- **The test split is small and sample-stratified.** Writer independence and performance on camera images remain unmeasured. A writer-grouped benchmark and a separate labeled upload dataset would provide stronger evidence.
- **Occlusion and perturbation tests have a narrow scope.** The heatmap depends on the size and value of the masked patches. The robustness experiments cover three synthetic transformations at fixed severities. Additional plausible changes could include translations, uneven lighting, and cropped strokes.

[Project explanation](PROJECT_EXPLANATION.md) · [Interview preparation](INTERVIEW_PREPARATION.md) · [MIT license](LICENSE)
