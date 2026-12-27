# Medical Imaging Paper Reproduction

A PyTorch reproduction of MedMNIST v2 classification and UNet++ nuclei segmentation, with one tested enhancement and targets fixed before training.

[![CI](https://github.com/SamyShaawat/medical-imaging-paper-reproduction/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/SamyShaawat/medical-imaging-paper-reproduction/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

![Seven DermaMNIST lesion classes and four nuclei images with mask outlines](docs/assets/samples.png)
*Training examples. DermaMNIST (top, from HAM10000, CC BY-NC 4.0) and BBBC038 nuclei (bottom, CC0). See [image sources](docs/assets/README.md).*

## Overview

This repository reproduces two published results: ResNet-18 on MedMNIST v2 (28 px images) and UNet++ on the nuclei data of the 2018 Data Science Bowl. Both are widely used baselines. Accuracy alone says little about the rare classes of DermaMNIST, and the UNet++ paper does not define its IoU.

The enhancement adds logit-adjusted cross-entropy, with and without flip and rotation augmentation, to the DermaMNIST baseline. It asks whether handling class imbalance raises balanced accuracy without losing much overall accuracy.

Targets, tolerances and success rules were fixed before training, and a miss is reported as a miss. The background is in the [design document](docs/design.md); the settings, rules and full lists of deviations are in the protocols for [MedMNIST](docs/protocols/medmnist.md), [UNet++](docs/protocols/unetpp.md) and the [enhancement](docs/protocols/enhancement.md).

## Results

| Measure | Published | Target range | Reproduced |
|---|---|---|---|
| DermaMNIST AUC, ResNet-18 (28) | 0.917 | 0.897 to 0.937 | 0.9115 ± 0.0050, pass |
| DermaMNIST accuracy, ResNet-18 (28) | 0.735 | 0.715 to 0.755 | 0.7377 ± 0.0070, pass |
| UNet++ mean IoU, no deep supervision | 92.44 ± 1.20 | 91.24 to 93.64 | 92.77 ± 0.05, pass |
| Enhancement on DermaMNIST | not in the paper | balanced accuracy gain above 0 with a 95% bootstrap confidence interval that excludes 0; accuracy drop at most 0.03 | gain 0.102 (0.056 to 0.148), accuracy +0.012, success |

Reproduced values are test set means and sample standard deviations over 3 seeds; the enhancement uses 5. All measures are in the tables for [MedMNIST](results/tables/medmnist.md), [UNet++](results/tables/unetpp.md) and the [enhancement](results/tables/enhancement.md).

Not everything matched. BreastMNIST AUC, 0.9213, is just outside its ±0.02 range on the high side; it is reported only and does not decide. Our U-Net scores a mean IoU of 92.54, above the paper's range of 90.57 ± 1.26. Its Dice is 93.69 against a published F1 of 83.64, so our setup clearly differs from the paper's in some way. The UNet++ advantage is therefore only 0.23 points here against 1.87 in the paper, and with 3 seeds on one split it shows a direction and no more; on seed 0 the U-Net is slightly ahead (92.80 against 92.77). UNet++ with deep supervision, at 92.34, did not beat plain UNet++ on mean IoU. The paper does not define its IoU. The pass holds for the definition in the authors' code, and we could not confirm that the paper's table used it.

The enhanced configuration (tau 0.5 with augmentation) was chosen on validation data and committed before it was tested. It raised balanced accuracy from 0.508 to 0.609, a gain of 0.102 with a 95% bootstrap interval of 0.056 to 0.148, and changed accuracy by +0.012. Augmentation alone reaches 0.552, so it accounts for part of the gain. Logit adjustment alone (tau 0.5) reaches 0.540 and lowers accuracy by 0.039, more than the 0.03 limit. Tau 1 with augmentation had a slightly higher test balanced accuracy (0.617) but lower accuracy (0.699), and it was not the chosen one. Melanoma recall rose from 0.36 to 0.55, while recall of melanocytic nevi fell from 0.89 to 0.84. According to a published analysis, 886 of the 2005 test images share a lesion with the training set, so the gain on unseen lesions is not known, and the interval is probably somewhat too narrow (see the [protocol](docs/protocols/enhancement.md#known-limitation)).

![Bar chart of test recall for each DermaMNIST class, baseline and chosen configuration](results/figures/recall.png)
*Recall of each DermaMNIST class, baseline against the chosen configuration.*

![Three nuclei test images with their true masks and the U-Net and UNet++ predicted masks](docs/assets/predictions.png)
*The best, median and worst test image by UNet++ Dice.*

![Animation of the UNet++ predicted nuclei mask changing over the training epochs](docs/assets/learning.gif)
*The UNet++ predicted mask on one validation image after each epoch.*

## Methods

**MedMNIST v2.** ResNet-18 with a 3x3 first convolution and no max-pool, trained from random initialisation with Adam for 100 epochs. The epoch with the best validation AUC is tested. DermaMNIST alone decides pass or miss (mean of 3 seeds); BloodMNIST and BreastMNIST are also reported.

**UNet++.** U-Net and UNet++ written in PyTorch, the latter with and without deep supervision, trained on 96x96 patches from a 50/20/30 split made by image. Each of the three models runs on 3 seeds, with early stopping on validation loss. The IoU averages background and nucleus over thresholds 0.50 to 0.95, following the authors' code.

```mermaid
flowchart LR
    A[Data] --> B[Train on fixed seeds]
    B --> C[Select on validation]
    C --> D[Test once]
    D --> E[JSON result]
    E --> F[Tables]
```

## Quick start

```bash
git clone https://github.com/SamyShaawat/medical-imaging-paper-reproduction.git
cd medical-imaging-paper-reproduction
uv sync
uv run pytest
```

With the datasets in place (see [Data](#data)), one training run and its test evaluation look like this:

```bash
# MedMNIST
uv run python -m medmnist_repro.train --dataset dermamnist --tau 0 --seed 0
uv run python -m medmnist_repro.evaluate --run dermamnist_tau0_noaug_s0 --select auc

# UNet++
uv run python -m unetpp.train --arch unetpp --seed 0
uv run python -m unetpp.evaluate --run unetpp_s0
```

The published result files are in the repository, and the scripts never overwrite a result. To repeat a run, first move them away with `mv results results-published`.

Experiments run on one NVIDIA GTX 1650 Ti with 4 GB of memory.

The demo notebooks [medmnist.ipynb](notebooks/medmnist.ipynb) and [unetpp.ipynb](notebooks/unetpp.ipynb) show the results with examples; they need the datasets and the result files.

## Monitoring runs

The full experiments run through two scripts that can be stopped and restarted, and their output can be kept in a log.

```bash
PYTHONUNBUFFERED=1 bash scripts/run_medmnist.sh 2>&1 | tee -a medmnist.log
PYTHONUNBUFFERED=1 bash scripts/run_unetpp.sh 2>&1 | tee -a unetpp.log
```

For live progress, follow a log from a second terminal. Every epoch prints one line, with the training loss and validation scores for MedMNIST and the training and validation loss for UNet++. `PYTHONUNBUFFERED=1` makes each line reach the log at once.

```bash
tail -f medmnist.log
```

To see the training loss and validation metrics of every run as curves, start MLflow and open http://127.0.0.1:5000 in the browser.

```bash
uv run --no-sync mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Each finished training run writes one `_val.json` file and each test writes one `_test.json` file in `results/medmnist/` or `results/unetpp/`. This command lists the finished runs of both experiments with their validation scores.

```bash
uv run --no-sync python scripts/show_runs.py
```

Validation scores are for watching progress. Reported results come only from the test files.

## Data

The datasets are not included in the repository.

| Dataset | Source | Use | Local path |
|---|---|---|---|
| DermaMNIST | [Zenodo](https://zenodo.org/records/10519652) | reproduction (decides pass or miss) and enhancement | `data/dermamnist.npz` |
| BloodMNIST | [Zenodo](https://zenodo.org/records/10519652) | reproduction (reported only) | `data/bloodmnist.npz` |
| BreastMNIST | [Zenodo](https://zenodo.org/records/10519652) | reproduction (reported only) | `data/breastmnist.npz` |
| Nuclei, BBBC038 `stage1_train` | [Broad Institute](https://data.broadinstitute.org/bbbc/BBBC038/) | UNet++ and U-Net | `data/nuclei/stage1_train/` (unzipped) |

The project covers 3 of the 18 MedMNIST datasets and 1 of the 6 UNet++ datasets.

## Project structure

```
src/
  medmnist_repro/   classification: model, loss, training, evaluation
  unetpp/           segmentation: data, models, metrics, training, evaluation
  runlog.py         seeds and result files
notebooks/          one demo notebook per reproduced paper
tests/              unit tests
results/            result files written by the scripts
docs/               design document
```

## Reproducibility

- Every run takes an explicit seed.
- GPU operations are not forced to be deterministic, so a repeated run can differ slightly from the published one.
- Dependencies are locked in `uv.lock`.
- Each result file records the configuration, seed, commit id and package versions.
- Scripts refuse to overwrite an existing result, and refuse uncommitted code changes unless told otherwise.
- CI runs lint and tests on every pull request.

## Papers

| Paper | Work |
|---|---|
| MedMNIST v2 (Yang et al., Scientific Data, 2023), [arXiv 2110.14795](https://arxiv.org/abs/2110.14795) | review, reproduce, enhance |
| UNet++ (Zhou et al., IEEE TMI, 2020), [arXiv 1912.05074](https://arxiv.org/abs/1912.05074) | review, reproduce |
| nnU-Net (Isensee et al., 2021), [arXiv 1904.08128](https://arxiv.org/abs/1904.08128) | review |
| Medical Image Segmentation Review: The Success of U-Net (Azad et al., 2024), [arXiv 2211.14830](https://arxiv.org/abs/2211.14830) | review |

## Acknowledgements and license

The ResNet-18 model follows the official [MedMNIST experiments repository](https://github.com/MedMNIST/experiments) (Apache-2.0). The segmentation loss and IoU definition follow the [UNet++ authors' code](https://github.com/MrGiovanni/UNetPlusPlus).

The code in this repository is licensed under [Apache-2.0](LICENSE). Datasets and papers keep their own licences, including the [dataset images shown here](docs/assets/README.md). The project began as coursework for the MSc course "AI in Medicine".

For research and teaching use only. Not for clinical use.
