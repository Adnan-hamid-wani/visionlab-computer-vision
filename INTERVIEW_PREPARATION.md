# VisionLab interview preparation

Use the answers as starting points. Open the corresponding app section or source file when a question calls for a concrete example.

### 1. What problem does VisionLab solve?

It classifies a single handwritten digit from 0 to 9 and makes the stages visible. I can trace a sample through preprocessing, inspect the features and class scores, and show where the model fails under specific perturbations.

### 2. Why did you choose this dataset?

Scikit-learn bundles 1,797 labeled digits in 8 × 8 grids. That size makes each pixel visible and lets me compare classical methods quickly on a CPU. The grids represent preprocessed writing, so I treat the dataset as a compact benchmark for learning and evaluation. [Dataset details](README.md#dataset-and-attribution).

### 3. How did you avoid tuning on the test set?

I split the examples into 1,437 training and 360 test images before searching. I tuned hyperparameters with five stratified folds inside the training portion. Only the selected configuration was refitted on all training images and evaluated on the held-out split.

### 4. What does stratification guarantee in this project?

It keeps roughly the same ratio of zeros, ones, and other classes across partitions. Stratification here is based on the digit label. Writer independence is unverified because the bundled dataset has no writer IDs.

### 5. Why put the features and classifier in a Pipeline?

The same feature code then runs during each cross-validation fit and every prediction. It also lets Joblib store the feature settings and the fitted classifier together. The app passes 8 × 8 arrays to the pipeline and receives predictions.

### 6. How do the raw-pixel and HOG features differ?

The raw vector records the brightness at each of 64 positions after scaling to [0, 1]. HOG summarizes the strength and direction of local brightness changes. HOG can represent similar stroke shapes even when individual brightness values differ.

### 7. How do you get 324 HOG features from an 8 × 8 digit?

The pipeline interpolates to 32 × 32. With 8 × 8 cells, there are four cells in each direction. That gives nine overlapping 2 × 2 cell blocks. Each block holds four cells with nine bins each, giving 9 × 4 × 9 = 324 values. The interpolation provides a working grid for gradient calculations while the input information still comes from the original 64 values.

### 8. Why compare Logistic Regression, Random Forest, and SVM?

They provide three different baselines. Logistic Regression learns linear class scores. Random Forest combines decisions from multiple trees. An RBF SVM allows nonlinear boundaries based on feature-space similarity. Comparing each with both feature representations shows how the choice of features affects each model.

### 9. Which model won, and which settings mattered?

The RBF SVM with HOG, `C=3.0` and `gamma="scale"`, had the highest mean training-fold macro F1 at 99.17%. `C` controls the penalty for training errors. `gamma` governs how quickly the kernel similarity shrinks with distance in feature space.

### 10. What was the final result, and how much do you trust it?

The model classified 359 of 360 test digits correctly, or 99.72% accuracy. Macro precision was 99.73%, and macro recall and F1 were 99.72%. These measurements describe one small split of the benchmark. One additional error would change accuracy by about 0.28 percentage points. [Results](README.md#model-development-and-measured-results).

### 11. Explain a real mistake the model made.

In the final test split, sample 69 was a 9 predicted as 4. I can select it in Model Evaluation and point to the true-9, predicted-4 cell of the confusion matrix. The input is only 8 × 8, so I use the visible pattern and optional occlusion map to explore why the model might have preferred 4.

### 12. Why select by macro F1 when the classes are fairly balanced?

Macro F1 computes one F1 score per digit and gives each score equal weight. It captures both precision and recall for each class. Accuracy is still easy to interpret, so the application reports both.

### 13. What does the app display instead of a confidence percentage?

The winning SVM exposes one-vs-rest decision scores. The application sorts the class scores to show the three highest. A score ranks the class under the SVM’s decision rule. To make meaningful probability claims, I would validate calibration on data reserved for that purpose or use a fold-based calibration procedure.

### 14. How does the upload pipeline handle dark ink?

It estimates the background from border pixels. When the background appears light, it inverts the image so the strokes become bright. It then subtracts the estimated background, adjusts the contrast, and resizes the image. Manual polarity helps when the border is misleading.

### 15. Why does the lab preserve grayscale after thresholding?

The mask helps find the foreground and can remove the background. The model was trained with a range of intensity levels. Keeping the remaining grayscale values preserves information about how much ink appears in each output cell after area downsampling.

### 16. What’s the difference between the threshold and denoising controls?

Denoising uses nearby pixels to reduce variation, with a Gaussian weighted average or a median. Thresholding picks which pixels count as foreground. A poorly chosen threshold can erase faint strokes, while excessive filtering can blur details that distinguish a digit.

### 17. What does the occlusion heatmap actually tell you?

Each cell is the original predicted-class score minus the score after one 2 × 2 patch is set to zero. A positive value means that hiding the patch reduced that score. The map depends on the chosen patch size and baseline and describes one run on one image.

### 18. How did you make the robustness experiment reproducible?

Each sweep uses the saved hold-out ordering, fixed severity levels, and the same trained model. Gaussian noise uses NumPy’s random generator with seed 42. Blur and rotation use deterministic OpenCV operations. The clean severity-zero result gives the reference for accuracy changes and prediction flips.

### 19. What did the robustness test reveal?

At Gaussian noise σ=3 on the [0, 16] scale, accuracy was 91.11%. Gaussian blur at σ=0.75 pixels gave 80.28%, and a 15° rotation gave 91.39%. Blur had the largest effect at those specific settings. A comparison would need a common severity scale to rank the transformations generally.

### 20. How would you validate this for a real use case?

I would collect labeled examples with the intended cameras, backgrounds, and handwriting styles. I would reserve a writer-separated evaluation set where writer IDs are available and measure failure modes such as blank and multiple-digit inputs. I would then test a calibrated rejection rule and measure accuracy and coverage together.
