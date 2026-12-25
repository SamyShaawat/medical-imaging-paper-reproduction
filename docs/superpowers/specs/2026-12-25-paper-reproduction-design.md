# Design: Paper Reproduction Project (AI in Medicine)

**Status: Approved 2026-12-25**
**Date:** 2026-12-25

Items marked **(our call)** are choices we made. The student did not ask for them and can change them.

## 1. Intent

This is the MSc course "AI in Medicine" project for Dr. Sameh.

**The course requires:**

- Choose 4 papers from the course list.
- Explain each one: methods, results, suggested improvements.
- One of the four must be a review paper.
- Submit: (1) a presentation on the implementation, (2) documentation covering all four papers, (3) a GitHub repository with the implementation.

**The student also wants:**

- Papers that are easy to understand.
- Two implementations that are easy and that match the published results.
- One of those two enhanced, with real room for improvement.

## 2. The four papers

| ID | Paper | What we do |
|----|-------|------------|
| C13 | MedMNIST v2 (Yang et al., Scientific Data, 2023; arXiv 2110.14795) | Review, implement, enhance |
| S4 | UNet++ (Zhou et al., IEEE TMI, vol. 39, issue 6, pp. 1856-1867, 2020; arXiv 1912.05074) | Review, implement |
| S1 | nnU-Net (Isensee et al., 2021) | Review only |
| R7 | Medical Image Segmentation Review: The Success of U-Net (Azad et al., 2024) | Review only (this is the required review paper) |

**How they connect:** UNet++ is a U-Net variant. R7 surveys the variants. nnU-Net argues that configuration matters more than new architecture. MedMNIST covers classification.

## 3. Goals, non-goals, anti-goals

**Goals**

- Four clear paper reviews.
- Two reproductions that pass the checks fixed in this document.
- One enhancement, tested fairly.
- A report, slides and a repository that the student can explain.

**Non-goals**

- Implementing nnU-Net or R7.
- Enhancing UNet++.
- UNet++'s five other datasets.
- MedMNIST 3D, 224 px, or the AutoML rows.
- State of the art results.
- Clinical use.

**Anti-goals (things we must not do)**

- Tune on the test set.
- Move a tolerance after seeing results.
- Hide a miss.
- Keep code that the student cannot explain.
- Commit datasets, paper PDFs, model weights, or the root `WORKFLOW.md`. That file belongs to another project and contains private server details.

## 4. Constraints

| Item | Value |
|------|-------|
| GPU | GTX 1650 Ti, 4 GB |
| RAM | 22 GB |
| CPU | 12 threads |
| OS | Linux |
| Python | System Python is 3.14. We pin Python 3.12 through `uv` **(our call)** |

**Data** (both links checked 2026-12-25)

| Dataset | Size | Source |
|---------|------|--------|
| DermaMNIST (npz) | 20 MB | Zenodo record 10519652 |
| Nuclei, BBBC038 `stage1_train.zip` | 83 MB | data.broadinstitute.org/bbbc/BBBC038/ |

## 5. Implementation 1: MedMNIST baseline

The protocol comes from the paper and the official repository `github.com/MedMNIST/experiments` (Apache-2.0).

| Setting | Value |
|---------|-------|
| Model | ResNet-18, 28 px variant (3x3 first convolution, no max-pool, as in the official `models.py`) |
| Initialisation | Random |
| Loss | Cross-entropy |
| Optimiser | Adam, learning rate 0.001 |
| Batch size | 128 |
| Epochs | 100 |
| Schedule | Learning rate x0.1 at epochs 50 and 75 |
| Normalisation | Mean 0.5, std 0.5 |
| Augmentation | None |
| Model selection | Epoch with the best validation AUC |
| Input channels | 3 for DermaMNIST and BloodMNIST. 1 for BreastMNIST, which is greyscale (the official script's default) |
| Checkpoints saved per run | Two: best validation AUC (reproduction) and best validation balanced accuracy (enhancement) |
| Test | Once per locked configuration |
| Metrics | AUC and accuracy from the `medmnist` package `Evaluator` |

**Published ResNet-18 (28) targets**

| Dataset | AUC | ACC | Role |
|---------|-----|-----|------|
| DermaMNIST | 0.917 | 0.735 | Decides the pass |
| BloodMNIST | 0.998 | 0.958 | Reported, does not decide |
| BreastMNIST | 0.901 | 0.863 | Reported, does not decide |

**Runs:** 3 seeds for each dataset.

**Pass:** decided by DermaMNIST alone. The mean is within ±0.02 of the published AUC and of the published ACC.

BloodMNIST and BreastMNIST are reported against the same ±0.02 but do not decide. BreastMNIST has only 156 test images, so ±0.02 accuracy is about 3 images.

## 6. Enhancement (DermaMNIST only)

### 6.1 Motivation

Counted from the actual data file:

| Split | Images | Count per class (7 classes) |
|-------|--------|------------------------------|
| Train | 7007 | 228, 359, 769, 80, 779, 4693, 99 |
| Validation | 1003 | not listed here |
| Test | 2005 | 66, 103, 220, 23, 223, 1341, 29 |

The data is very imbalanced. A model that always predicts the largest class gets test accuracy 0.669. The published accuracy is 0.735. So accuracy alone says little about the small classes.

The MedMNIST paper itself says there is "no severe class imbalance" in its datasets. The DermaMNIST counts above contradict this.

**Question:** does handling the imbalance raise balanced accuracy without losing much overall accuracy?

### 6.2 Four arms

Each arm changes one thing from E0, except E3, which combines the two changes.

| Arm | Description |
|-----|-------------|
| E0 | The reproduced baseline |
| E1 | Logit-adjusted cross-entropy (defined below), tau = 0.5 or 1.0 |
| E2 | Flips and 90-degree rotations, with plain cross-entropy |
| E3 | E1 and E2 together, tau = 0.5 or 1.0 |

**E1, exact definition:**

- A change to the loss only. Sampling stays natural (no balanced sampler).
- During training, add tau x log(train class prior) to the logits.
- At validation and test, use the unadjusted logits.

**Runs:** both values of tau are run for E1 and E3. That gives 6 configurations (E0, E1 x2, E2, E3 x2) x 5 seeds = 30 small runs. E0 reuses the 3 baseline seeds and adds 2.

**Checkpoint selection:** best validation balanced accuracy, for all arms, including a re-selected E0. This keeps the comparison fair. The reproduction in Section 5 still selects by best AUC.

**Choosing the proposed configuration (validation only):**

- Candidates are the E1 and E3 configurations only. E2 is an ablation.
- Pick the highest mean validation balanced accuracy among candidates whose mean validation accuracy is no more than 0.03 below E0.
- If none qualifies, pick the highest balanced accuracy and expect criterion 2 (Section 6.4) to fail.
- The rare classes have only 12 and 14 validation images, so this ranking is noisy.

### 6.3 Metrics

- **Primary:** test balanced accuracy.
- **Secondary:** per-class recall, macro F1, AUC, accuracy, confusion matrix.

### 6.4 Rules and success criterion (fixed now)

- This protocol is locked **before** step 2 (MedMNIST baseline), because the baseline step already scores E0 on test.
- The proposed configuration is chosen on validation only.
- Test data is used once per locked configuration.
- Only the chosen configuration gets the confirmatory test against E0. The others are shown as descriptive results.

**Success** needs both:

1. The mean paired gain in balanced accuracy over E0 is above 0, with a 95% bootstrap confidence interval that excludes 0. The bootstrap has two levels: it resamples both seeds and test images. We also show the gain for each seed.
2. Accuracy falls by no more than 0.03.

If the enhancement fails, we report that honestly. A negative result with analysis is still a valid contribution.

### 6.5 What the contribution is

Logit adjustment is an existing technique. It is not our invention. Our contribution is applying it to this benchmark, evaluating it with metrics the benchmark does not report, and the ablation (the four arms).

### 6.6 Known limitation

HAM10000, the source of DermaMNIST, has several photos of some lesions. MedMNIST splits by image. So the same lesion may appear in both train and test. We will look for published evidence during the paper review and cite it only after checking it.

## 7. Implementation 2: UNet++ on nuclei

**Data:** Data Science Bowl 2018, 670 images.

### 7.1 From the paper

| Setting | Value |
|---------|-------|
| Split | Random 50/20/30 (335 train, 134 validation, 201 test) |
| Patches | 96x96 |
| Stride | 32 for train and validation, 1 at test |
| Optimiser | Adam, learning rate 3e-4 |
| Stopping | Early stopping on validation |
| Loss | Hybrid: cross-entropy plus soft Dice, equal weights on every deep supervision output |
| Channel widths | 32-64-128-256-512 |

**Targets** (IoU, mean ± sd over the paper's 20 trials)

| Model | IoU | Parameters |
|-------|-----|------------|
| U-Net | 90.57 ± 1.26 | 7.8M |
| UNet++ without deep supervision | 92.44 ± 1.20 | 9.0M |
| UNet++ with deep supervision | 92.37 ± 0.98 | 9.0M |

### 7.2 Which IoU?

The paper does not define its IoU, and its tables do not fit plain foreground IoU.

| Model | IoU in the paper | F1 in the paper |
|-------|------------------|-----------------|
| UNet++ with deep supervision | 92.37 | 90.14 ± 3.82 |
| U-Net | 90.57 | 83.64 ± 2.97 |

For one set of foreground masks, Dice/F1 can never be below IoU. So this IoU must be something else.

The authors' code (`github.com/MrGiovanni/UNetPlusPlus`, `keras/helper_functions.py`) has a `mean_iou` function. It averages the IoU of background and nucleus over thresholds 0.50 to 0.95 in steps of 0.05. This is the most likely definition, but we could not confirm that the table used it.

**Locked decision:**

- **Primary metric:** that `mean_iou` definition, computed over all test pixels pooled.
- **Also reported:** foreground Dice/F1 at threshold 0.5, against the paper's F1 (UNet++ with deep supervision 90.14 ± 3.82, U-Net 83.64 ± 2.97).
- **Also reported:** plain foreground IoU at threshold 0.5, with no target.

### 7.3 What we build

- U-Net and UNet++ written by hand in PyTorch. UNet++ has a deep supervision switch.
- 3 arms x 3 seeds = 9 runs. All runs use the same split.
- Two 3x3 convolutions per node, 2x2 transposed-convolution upsampling, no batch norm **(our call)**. Expected parameters: 7.76M (U-Net) and 9.04M (UNet++).
- Loss for all three arms, including U-Net: 0.5 x binary cross-entropy + (1 - soft Dice). This follows the authors' `bce_dice_loss`.
- At test, the deep supervision arm uses the average of its four outputs (the paper's ensemble mode).

### 7.4 Checks

1. **First:** parameter counts are within 5% of 7.8M (U-Net) and 9.0M (UNet++).
2. **Pass** is decided by UNet++ **without** deep supervision: its mean IoU is inside 92.44 ± 1.20 (91.24 to 93.64).
3. **Reported:** the deep supervision arm, against 92.37 ± 0.98.
4. **Reported separately:** UNet++ mean IoU above our U-Net mean IoU. This is directional only: 3 seeds on one split, a paper gap of 1.87 and standard deviations near 1.2.

### 7.5 Deviations from the paper

| Paper | Ours |
|-------|------|
| Keras | PyTorch |
| Loss as written in Eq. 2 | The authors' code version: 0.5 x BCE + (1 - soft Dice) |
| Authors' split (the list is not in the paper) | Our random split |
| Test stride 1 | Test stride 16 with averaged overlaps, to save compute |
| 20 trials | 3 trials |
| Not applicable | Mixed precision |

### 7.6 Details the paper does not fix (our calls)

All items below are **our calls**.

- Fixed split seed 0. No stratification.
- Drop the alpha channel. Scale pixels to 0-1.
- Pad images that are smaller than the patch size or not divisible by the patch grid.
- Early stopping patience 10, maximum 100 epochs.
- Batch size set by a memory pilot.

The split is made at image level **before** cutting patches, so no patch leaks between sets.

### 7.7 Main risk and miss procedure

UNet++ is the less certain of the two matches, because the metric is unclear and the split is random.

The first locked result is the verdict and stays in the report. If we miss, we then investigate using validation data, in this order:

1. Metric definition
2. Split
3. Preprocessing
4. Training length

Any rerun is labelled exploratory and cannot change the verdict. We record what we find. We never tune on the test set.

## 8. Repository layout

The layout is kept small.

```
README.md
pyproject.toml
uv.lock
src/
  medmnist_repro/     data, training, evaluation, enhancement flags
  unetpp/             data.py, models.py, train.py, evaluate.py
tests/                parameter counts, metric values on hand-made masks,
                      loss, split has no overlap, logit adjustment
notebooks/            one demo notebook per implemented paper
results/              small JSON/CSV files and figures (committed)
.github/workflows/ci.yml   lint and tests
video/                demo video source (HyperFrames)
docs/
  reviews/            four review files
  report/             final document
  slides/
  WORKFLOW.md
```

- The demo notebooks load saved results and show examples. They do not retrain.
- `data/`, `checkpoints/`, `papers/`, `mlflow.db`, `mlruns/`, `mlartifacts/` and the root `WORKFLOW.md` are gitignored.
- Every number in the report and the slides comes from a file in `results/` made by a script.

## 9. Documentation and deliverables

**Each of the four reviews uses the same template:**

1. Problem
2. Data
3. Method in simple words, with one diagram
4. Results, with the key table
5. Strengths
6. Weaknesses
7. Our suggested improvements
8. Link to our work

**The two implemented papers also add:**

- A table of published results against ours.
- Deviations.
- An explanation of the gaps.

**Final files**

| Deliverable | Format |
|-------------|--------|
| Report | Word and PDF |
| Slides | PowerPoint, about 15 slides, focused on the implementation, with one or two slides on the two discussion papers |
| Code | GitHub repository |

Extra, not required by the course: a demo video made with HyperFrames.

## 10. Approaches considered

| Approach | Good | Bad | Decision |
|----------|------|-----|----------|
| 1. Small PyTorch scripts plus one demo notebook per paper | The student can explain every line. Runs on their GPU. | We must write the models ourselves. | **Chosen by the student** |
| 2. Authors' code | Closest to the original | UNet++ is in Keras, was run on three 12 GB TITAN X cards, and is harder to explain | Not chosen |
| 3. Notebooks only | Quickest to show | Harder to rerun and test | Not chosen |

We also considered CE-Net as the second implemented paper and dropped it. It uses batch 8 at 448 px on a 12 GB card.

## 11. Order of work, with checks

| Step | Work | Check before moving on |
|------|------|------------------------|
| 0 | Repository and environment | Environment installs and the GPU is visible |
| 1 | Speed and memory pilot on both tasks | Run lengths are set, and we decide if any seed runs move to a free cloud GPU |
| Before 2 | Lock the protocols of steps 2 and 3 | Both are written down and committed |
| 2 | MedMNIST baseline | Result recorded as pass or miss (Section 5) |
| 3 | Enhancement | Result recorded as pass or miss (Section 6.4) |
| 4 | UNet++ | Result recorded as pass or miss (Section 7.4) |
| 5 | Four reviews (can be written while models train) | Each follows the template in Section 9 |
| 6 | Report, notebooks, slides | Every number traces to a file in `results/` |
| 7 | Demo video (extra, first to drop if time runs short) | Student approved the preview, and every number is traced |
| 8 | Final clean-clone check and GitHub push | A fresh clone works, and no ignored material is in it |

A miss does not block the next step.

We give no time estimates here. The pilot in step 1 will supply them.

## 12. Decisions by the student

- Deadline: Monday 2026-12-28.
- Solo work.
- Repository: `medical-imaging-paper-reproduction`, public (renamed 2026-12-25 from `biomedical-image-classification-segmentation`).
- Implementation format (2026-12-25): PyTorch scripts plus one demo notebook per implemented paper, with CI.
- CI: GitHub Actions (`.github/workflows/ci.yml`) on every pull request and on pushes to `dev`: `uv sync --locked`, `uv run ruff check .`, `uv run pytest`. CPU only, no datasets, no training. Tests use synthetic data. Once it has passed on a pull request, it becomes a required check on `dev`.
- The default branch is `dev` (renamed from `main`), protected on GitHub. Changes go in only through pull requests.
- Demo video (2026-12-25): made with HyperFrames after the report and slides. It is extra, not a course requirement.
- MLflow (2026-12-25): both training commands also log to MLflow, locally, to view and compare runs. `results/*.json` stays the only source for reported numbers.

## 13. Left to the builder

- Plotting style.
- Internal structure of files.
- Logging.
