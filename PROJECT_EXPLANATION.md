# How VisionLab works

VisionLab classifies single handwritten digits. Its 8 × 8 input makes the whole process inspectable. You can look at every pixel, compare two feature representations, and see where a particular prediction starts to change.

## 1. A digit is a grid of numbers

A grayscale image stores one brightness value per pixel. In this dataset, a value of 0 represents an empty region and 16 represents the largest recorded amount of ink. The original preprocessing counted foreground pixels in each 4 × 4 region of a 32 × 32 bitmap, producing an 8 × 8 grid. The label says which digit the writer intended. The model receives the grid, and the label is available during training and evaluation. [Dataset description and attribution](README.md#dataset-and-attribution).

## 2. An upload needs preprocessing

Pillow checks the actual file format and dimensions, fixes EXIF orientation, and handles transparency. OpenCV converts the resulting RGB image to grayscale. In auto mode, the border median is used to guess whether the background is light. Dark ink on a light background is inverted so digit strokes have higher intensities. The pipeline subtracts the estimated background level, scales the remaining contrast, and resizes the image with its aspect ratio intact.

The lab exposes Gaussian and median filtering. Gaussian filtering replaces each pixel by a weighted average of its neighbors. Median filtering chooses the middle value of the nearby pixels and can reduce isolated specks. Both can also remove thin strokes.

Thresholding builds a foreground mask. With manual thresholding you choose a cutoff from 0 to 255. Otsu’s method chooses a cutoff by finding the split that maximizes separation between two groups in the intensity histogram. The mask can remove background pixels while keeping grayscale intensities inside the foreground. Centering crops to the estimated foreground box, fits the crop to the canvas, and shifts its intensity centroid toward the center within the canvas bounds. Area interpolation then averages regions down to 8 × 8 and scales the final values to [0, 16].

In the dataset path, the lab shows a resized preview and a threshold preview. The default inference grid stays equal to the native image. To explore the effect of preprocessing a dataset digit, enable masking, centering, or a filter.

## 3. Pixels and HOG describe different properties

**Raw pixels** are the flattened 8 × 8 grid divided by 16. A pixel feature says how much ink is at one position. Even a small move can change several entries.

**Histogram of Oriented Gradients (HOG)** summarizes the directions of brightness changes. VisionLab interpolates the image to 32 × 32, divides it into 8 × 8 pixel cells, and accumulates gradient magnitudes in nine direction bins per cell. A 2 × 2 cell block produces 36 numbers, and neighboring blocks overlap and are normalized. A 4 × 4 cell grid contains nine such blocks, so the output has 324 values. The orientation drawing illustrates the local gradient bins alongside the processed image.

## 4. Three classifiers learn from the same task

Logistic Regression learns a weighted linear score for each class. Random Forest combines trees trained on resampled data and examines random subsets of features at splits. An RBF SVM uses feature-space similarity to learn nonlinear boundaries. Scikit-learn’s SVM fits pairwise class boundaries and exposes a vector of one-vs-rest decision scores for class ranking.

The model and its feature transformer form one scikit-learn pipeline. Calling `predict` on 8 × 8 images applies exactly the same feature settings used during fitting.

## 5. Model selection and final evaluation answer different questions

Stratification keeps digit proportions similar across the partitions. VisionLab holds out 360 images at the start and uses five folds of the remaining 1,437 images to compare settings. The winner is the setting with the highest mean macro F1. After refitting on all 1,437 training examples, the winner predicts the 360 held-out labels once for the clean report.

Accuracy is the share of correct predictions. For a given digit, precision asks what fraction of predictions for that digit were correct. Recall asks what fraction of true examples of that digit were found. F1 takes the harmonic mean of the two. Macro averages give every digit class equal weight. The confusion matrix places true labels on rows and predicted labels on columns. In this run, the 9 → 4 entry shows where the only error landed. [Measured results](README.md#model-development-and-measured-results).

## 6. Scores and occlusion can help explain an individual prediction

The selected SVM’s decision scores give a ranking among the ten labels. A top score indicates which label the model prefers. It does not quantify the chance that a prediction is correct.

For a patch occlusion map, VisionLab chooses the predicted digit and measures its score on the original image. It sets each 2 × 2 patch to zero in a separate copy and measures the score again. The difference fills a cell in the 4 × 4 map. A positive value means covering that patch reduced the selected class score. A negative value means covering it raised the score. This is a local sensitivity check for a particular image and masking rule. Several patches may interact, and zeroing a patch can create an unfamiliar stroke pattern.

## 7. Robustness measures sensitivity to specific changes

Noise adds seeded Gaussian values in the original intensity units, then clips the image to [0, 16]. Blur applies a Gaussian kernel whose standard deviation is measured in pixels. Rotation uses bilinear interpolation around the center of the 8 × 8 image and fills exposed space with zero. Each sweep starts with the clean images at severity zero and changes one setting at a time.

The application reports accuracy, the change from clean accuracy in percentage points, and the share of predictions that flipped. A flip can improve an individual prediction if the clean model got it wrong. The fixed seed reproduces the same noise pattern at a given severity and test ordering. These tests quantify sensitivity on this small benchmark. A photograph can introduce very different sources of error, including lighting, framing, and handwriting styles.

## 8. The running app uses a saved release

The training command writes one Joblib pipeline and one JSON report. The JSON carries a checksum that pairs the two files. Streamlit loads and caches the pair, so a page visit only prepares an input, reads measured results, or runs inference. Re-running training with the pinned environment and the same dataset split reproduces the development protocol and generates a new pair.
