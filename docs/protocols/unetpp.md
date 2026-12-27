# Protocol: U-Net and UNet++ on nuclei

Fixed on 2026-12-25, before any full training run.

Reproduction of the nuclei results of UNet++ (Zhou et al., IEEE TMI 39(6), 2020; arXiv 1912.05074). Background: [design](../design.md), section 7. The authors' code is `github.com/MrGiovanni/UNetPlusPlus`.

## Arms

| Arm | Model |
|-----|-------|
| `unet` | U-Net |
| `unetpp` | UNet++ without deep supervision (decides the pass) |
| `unetpp_ds` | UNet++ with deep supervision |

## Settings

| Setting | Value | Source |
|---------|-------|--------|
| Data | Data Science Bowl 2018 (BBBC038 `stage1_train`), 670 images; the target is the union of the nucleus masks | Paper (design, section 7) |
| Split | Random 50/20/30 by image: 335 train, 134 validation, 201 test | Paper (design, section 7.1) |
| Split seed | 0, no stratification, same split for all runs | Our choice |
| Preprocessing | Drop alpha, repeat grey to 3 channels, scale to 0-1, reflect-pad bottom and right to the patch grid; no augmentation | Our choice |
| Patch size | 96x96 | Paper (design, section 7.1) |
| Train and validation stride | 32 | Paper (design, section 7.1) |
| Test stride | 16, overlapping probabilities averaged | Our choice |
| Channel widths | 32-64-128-256-512 | Paper (design, section 7.1) |
| Node | Two 3x3 convolutions with ReLU, no batch norm; 2x2 transposed-convolution upsampling | Our choice |
| Weight initialisation | He normal, zero bias, all convolutions and transposed convolutions | Authors' code (`keras/helper_functions.py`) |
| Optimiser | Adam, learning rate 3e-4 | Paper (design, section 7.1) |
| Loss | 0.5 x binary cross-entropy + (1 - soft Dice), summed with equal weight over the outputs | Authors' code (`bce_dice_loss`); equal weights from the paper |
| Batch size | 16 | Our choice |
| Precision | Full precision (float32) | Our choice |
| Training patches per epoch | 3000, a fresh random sample each epoch, the same number for all arms | Our choice |
| Validation patches | One fixed random subset of 2000, identical for all arms and seeds | Our choice |
| Model selection | Epoch with the lowest validation loss | Our choice |
| Stopping | Early stopping on validation | Paper (design, section 7.1) |
| Patience and maximum | 10 epochs, at most 100 epochs | Our choice |
| Deep supervision at test | Mean of the four output probabilities | Paper (ensemble mode; design, section 7.3) |

Why these values: the compute budget is one 4 GB GPU, and the split holds far more patches than one epoch uses. In the speed measurements (`results/pilot.json`), float16 was slower than float32 and gave NaN loss in several cases, and for UNet++ batch 64 was no faster than batch 16.

## Targets and pass rule

| Model | IoU (paper, mean ± sd of 20 trials) | Foreground F1 (paper) | Parameters |
|-------|-------------------------------------|-----------------------|------------|
| U-Net | 90.57 ± 1.26 | 83.64 ± 2.97 | 7.8M |
| UNet++ without deep supervision | 92.44 ± 1.20 | no target | 9.0M |
| UNet++ with deep supervision | 92.37 ± 0.98 | 90.14 ± 3.82 | 9.0M |

1. First: parameter counts are within 5% of 7.8M (U-Net) and 9.0M (UNet++). Expected: 7.76M and 9.04M.
2. Pass: decided by UNet++ without deep supervision. Its mean IoU over seeds is inside 92.44 ± 1.20 (91.24 to 93.64).
3. Reported: the deep supervision arm against 92.37 ± 0.98.
4. Reported separately: whether UNet++ mean IoU is above our U-Net mean IoU. This is directional only: 3 seeds on one split, a paper gap of 1.87 and standard deviations near 1.2.

## Seeds

0, 1, 2 for each arm (9 runs).

A failed or interrupted run is resumed or rerun with the same seed, never replaced by another seed. The MedMNIST script runs first, then the UNet++ script.

The verdict needs all three seeds of the UNet++ arm without deep supervision; otherwise it is "not determined".

## Metrics

All are computed over all test pixels pooled, after stitching each image back to its own size.

- IoU (primary, `mean_iou`): for each threshold t in 0.50, 0.55, ..., 0.95, a pixel is nucleus if its probability is above t; take the mean of the nucleus IoU and the background IoU; then average over the ten thresholds. The paper does not define its IoU, and its tables are inconsistent with plain foreground IoU. This definition follows `mean_iou` in the authors' `keras/helper_functions.py`; that the paper's table used it could not be confirmed.
- Dice/F1: 2TP / (2TP + FP + FN) for the nucleus class at threshold 0.5, against the paper's F1.
- Foreground IoU: TP / (TP + FP + FN) at threshold 0.5, reported with no target.

Result files store fractions; multiply by 100 to compare with the paper.

## Commands

Run from the repository root with committed code and the data in `data/nuclei/stage1_train` (exactly 670 image folders). The settings above are the defaults; a run with a non-default `--epochs`, `--batch`, `--patches-per-epoch` or `--val-patches` gets `_pilot` appended to its name.

Training (skips finished runs):

```bash
bash scripts/run_unetpp.sh
```

One run:

```bash
uv run --no-sync python -m unetpp.train --arch unetpp --seed 0
```

Test, once per run, after training:

```bash
for seed in 0 1 2; do
  for arch in unet unetpp unetpp_ds; do
    uv run --no-sync python -m unetpp.evaluate --run "${arch}_s${seed}"
  done
done
```

## Deviations from the paper

| Paper | Here |
|-------|------|
| Keras | PyTorch |
| Trains on all patches | 3000 randomly sampled training patches per epoch |
| Validation on all validation patches | A fixed random subset of 2000 |
| Loss as written in Eq. 2 | The authors' code version: 0.5 x BCE + (1 - soft Dice) |
| Authors' split (not listed in the paper) | Our random split |
| Dropout 0.5 after each 3x3 convolution and L2 weight decay 1e-4 on convolution kernels (in the authors' released code; not mentioned in the paper) | Neither |
| Transposed convolutions keep the Keras default initialiser (authors' code) | He normal, as for the other convolutions |
| Test stride 1 | Test stride 16 with averaged overlaps |
| 20 trials | 3 seeds on one split |

## If the pass rule is missed

The first locked result is the verdict and stays. Any investigation then uses validation data only, in this order: metric definition, split, preprocessing, training length. A rerun is labelled exploratory and cannot change the verdict. Nothing is tuned on the test set.

## Results

Parameter counts (rule 1), from `build_model`: U-Net 7,760,097 (7.76M) and UNet++ 9,042,177 (9.04M) without deep supervision, 9,042,276 with it. All are within 5% of 7.8M and 9.0M.

| Model | Measure | Published | Ours (mean ± sd) | Target range | Result | Role |
| --- | --- | --- | --- | --- | --- | --- |
| U-Net | mean IoU | 90.57 ± 1.26 | 92.54 ± 0.34 | 89.31 to 91.83 | miss | reported only |
| U-Net | Dice/F1 | 83.64 ± 2.97 | 93.69 ± 0.19 | 80.67 to 86.61 | miss | reported only |
| UNet++ | mean IoU | 92.44 ± 1.20 | 92.77 ± 0.05 | 91.24 to 93.64 | pass | decides |
| UNet++ deep supervision | mean IoU | 92.37 ± 0.98 | 92.34 ± 0.10 | 91.39 to 93.35 | pass | reported only |
| UNet++ deep supervision | Dice/F1 | 90.14 ± 3.82 | 93.78 ± 0.05 | 86.32 to 93.96 | pass | reported only |

Verdict (UNet++ without deep supervision, mean IoU): **pass**. Values in percent, test set, mean ± sample sd over seeds 0 to 2.

Foreground IoU (no target): U-Net 88.13 ± 0.34, UNet++ 88.26 ± 0.01, UNet++ with deep supervision 88.28 ± 0.08.

Our U-Net is above the paper's range for both IoU and Dice, so UNet++ leads it by only 0.23 points of mean IoU against 1.87 in the paper. With 3 seeds on one split this is directional only. Deep supervision (92.34) did not beat plain UNet++ (92.77) on mean IoU; on Dice and foreground IoU the two are almost equal.
