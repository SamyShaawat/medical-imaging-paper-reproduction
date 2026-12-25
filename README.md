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

Targets, tolerances and success rules were fixed before training, and a miss is reported as a miss. The full protocol is in the [design document](docs/design.md).

## Results

| Measure | Published | Target range | Reproduced |
|---|---|---|---|
| DermaMNIST AUC, ResNet-18 (28) | 0.917 | 0.897 to 0.937 | training in progress |
| DermaMNIST accuracy, ResNet-18 (28) | 0.735 | 0.715 to 0.755 | training in progress |
| UNet++ mean IoU, no deep supervision | 92.44 ± 1.20 | 91.24 to 93.64 | training in progress |
| Enhancement on DermaMNIST | not in the paper | balanced accuracy gain above 0 with a 95% bootstrap confidence interval that excludes 0; accuracy drop at most 0.03 | training in progress |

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

Experiments run on one NVIDIA GTX 1650 Ti with 4 GB of memory.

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

Each finished training run writes one `_val.json` file and each test writes one `_test.json` file in `results/medmnist/` or `results/unetpp/`. This command prints the validation scores of the best AUC checkpoint for each finished MedMNIST run.

```bash
python3 - <<'PY'
import json, pathlib
for path in sorted(pathlib.Path("results/medmnist").glob("*_val.json")):
    m = json.loads(path.read_text())["metrics"]["auc"]
    print(f"{path.stem[:-4]} epoch {m['epoch'] + 1} auc {m['auc']:.3f} acc {m['acc']:.3f} bacc {m['bacc']:.3f}")
PY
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
tests/              unit tests
results/            result files written by the scripts
docs/               design document
```

## Reproducibility

- Every run takes an explicit seed.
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
