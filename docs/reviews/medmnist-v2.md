# Review: MedMNIST v2

Yang et al., "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification", Scientific Data, 2023. Page and table numbers below refer to the arXiv version, 2110.14795. Full references are in [references.bib](references.bib).

## Problem

Medical image datasets differ in imaging method, size and type of task (p. 1). The authors argue that it is hard to tell whether a model design generalises when it is tested on only a few of them (p. 1). Real data also needs a lot of preparation and some medical background.

Their answer is a collection of small datasets in one common format, with fixed splits, so that methods can be compared on equal terms (p. 2).

## Data

The collection has 12 datasets of 2D images and 6 of 3D volumes, with 708,069 images and 9,998 volumes (p. 1). Images are 28 × 28 pixels and volumes 28 × 28 × 28 (p. 1). The source images were resized with cubic spline interpolation (p. 3).

Official splits of the source datasets are reused where they exist. Otherwise the paper says the data is split at patient level in the ratio 7:1:2 (p. 3).

We use three of the 2D datasets.

| Dataset | Content | Classes | Train / validation / test |
|---|---|---|---|
| DermaMNIST | Skin lesion photos from HAM10000 (p. 4) | 7 (Table 2) | 7,007 / 1,003 / 2,005 (Table 2) |
| BloodMNIST | Single normal blood cells (p. 5) | 8 (Table 2) | 11,959 / 1,712 / 3,421 (Table 2) |
| BreastMNIST | Breast ultrasound (p. 5) | 2 (Table 2) | 546 / 78 / 156 (Table 2) |

BreastMNIST had three source classes. The authors merged normal and benign into one class, against malignant, because the images are so small (p. 5).

## Method

The paper is mainly a dataset paper, and the models are baselines. For 2D data these are ResNet-18 and ResNet-50 at input size 28 or 224, where 224 means the small image scaled up again (p. 6). A ResNet is a convolutional network with shortcut connections that add a block's input to its output, which makes deeper networks easier to train.

Training uses cross-entropy loss, batch size 128, the Adam optimiser with learning rate 0.001, and 100 epochs (p. 6). The learning rate is multiplied by 0.1 after epochs 50 and 75 (p. 6). The validation set is used for early stopping (p. 6). The paper also tests three AutoML tools, which search for a model automatically (p. 7).

Two metrics are reported (p. 7). Accuracy (ACC) is the share of correct predictions. The area under the ROC curve (AUC) measures how well the model's scores rank the correct class above the others, without fixing a threshold.

```mermaid
flowchart LR
    A[Public source datasets] --> B[Resize to a common small size]
    B --> C[Fixed train, validation and test splits]
    C --> D[Train baseline on train]
    D --> E[Pick the model on validation]
    E --> F[Report AUC and accuracy on test]
```

## Results

Each value in the paper is the mean of at least 3 trials (p. 7). The rows below are the published ResNet-18 results at size 28, which are our reproduction targets.

| Dataset | AUC | ACC | Source |
|---|---|---|---|
| DermaMNIST | 0.917 | 0.735 | (Table 3) |
| BloodMNIST | 0.998 | 0.958 | (Table 3) |
| BreastMNIST | 0.901 | 0.863 | (Table 3) |

Over all 2D datasets, this model averages AUC 0.922 and ACC 0.819 (Table 5). Google AutoML Vision has the highest average AUC, 0.927, but a lower average ACC, 0.809 (Table 5). The authors conclude that it does not always beat the ResNet baselines (p. 7). They also say that size 224 generally does better than size 28 (p. 7). BreastMNIST goes the other way for ResNet-18, with ACC 0.833 at 224 and 0.863 at 28 (Table 3).

## Strengths

We think these are the main strengths.

- The fixed format and splits make comparison easy, and the data and code are public (p. 9).
- The datasets cover very different sizes, from hundreds of images to hundreds of thousands (Table 2).
- The small images let a student train the baselines on a modest graphics card.
- The authors state clearly that the data is not meant for clinical use, because the low resolution may lose signs of disease (p. 9).

## Weaknesses

The paper justifies its two metrics partly by saying there is "no severe class imbalance" in the datasets (p. 7, section "Evaluation"). DermaMNIST does not fit this. Our count of the training file gives 228, 359, 769, 80, 779, 4,693 and 99 images for the seven classes (our count). The largest class is about 59 times the smallest (our calculation from those counts). A model that always predicts the largest class would reach a test accuracy of 0.669 (our calculation), against the published 0.735 (Table 3). No per-class result is reported, so the reader cannot see how the rare classes do.

HAM10000 contains several images of some lesions, which allows leakage between splits. The paper says that DermaMNIST was split by image (p. 4), although its general rule for data without an official split is patient level (p. 3). Abhishek et al. matched the split files to lesion identifiers and found 886 test images, from 641 lesions, whose lesion also appears in training (Abhishek et al., section 2.1.1 of the arXiv version). Their corrected set, DermaMNIST-C, moves such images into training (same section). With ResNet-18 at size 28 it scores AUC 0.946 and ACC 0.825 (Abhishek et al., Table 1). This is higher than the original, but the two sets differ in which images are used for training and testing. We therefore think these figures do not show how much the leak itself changes the score.

Few details are given about variation. The result tables give means only, with no standard deviation or confidence interval (Tables 3 and 4). With 156 test images in BreastMNIST (Table 2), one image is about 0.6 points of accuracy (our calculation), so small gaps between methods may be noise.

The text and the code also differ. The paper says grey images are always converted to three channels (p. 6). In the official training script this happens only when an option called `as_rgb` is switched on (MedMNIST experiments repository). This matters for reproducing BreastMNIST.

## Suggested improvements

- Split DermaMNIST by lesion in the official release.
- Report balanced accuracy (the average recall over classes) and recall for each class, next to AUC and ACC.
- Give the spread across trials for every result.
- Correct the statement about imbalance and describe the class counts of each dataset.

## Link to our work

We reproduce the ResNet-18 (p. 6) baseline at size 28 on the three datasets above, with the paper's optimiser, batch size, epochs and learning rate steps (p. 6). We follow the official script's default and give BreastMNIST one input channel. We run 3 seeds per dataset (our protocol). DermaMNIST alone decides success, with a tolerance of 0.02 on AUC and ACC (our protocol).

Our enhancement targets the imbalance on DermaMNIST. We use logit adjustment (Menon et al.), which changes the training loss so that rare classes need a larger score margin. It is an existing technique, not our invention. We compare it, with and without flips and rotations, against the baseline, and judge it mainly by balanced accuracy (our protocol). We keep the official split so that our numbers can be compared with the paper, which means the lesion leak also affects our scores. The baseline passes on DermaMNIST and the enhancement meets both success criteria (see the [baseline results](../protocols/medmnist.md#results) and [enhancement results](../protocols/enhancement.md#results)).
