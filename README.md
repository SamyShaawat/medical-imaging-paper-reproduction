# Biomedical Image Classification and Segmentation

This is a solo MSc course project (AI in Medicine). Its aim is to reproduce two published papers, test one enhancement and review four papers.

## Status

In progress. No training run is finished and there are no results yet. The [project board](https://github.com/users/SamyShaawat/projects/4) shows what is done, in progress and not started.

## Papers

| Paper | Work |
|---|---|
| MedMNIST v2 (Yang et al., Scientific Data, 2023, [arXiv 2110.14795](https://arxiv.org/abs/2110.14795)) | review, reproduce, enhance |
| UNet++ (Zhou et al., IEEE TMI, 2020, [arXiv 1912.05074](https://arxiv.org/abs/1912.05074)) | review, reproduce |
| nnU-Net (Isensee et al., 2021) | review |
| Medical Image Segmentation Review: The Success of U-Net (Azad et al., 2024) | review |

## Targets

These were fixed before training.

- DermaMNIST, ResNet-18 at 28 px: AUC 0.917 and accuracy 0.735, each within 0.02.
- UNet++ without deep supervision on nuclei: mean IoU from 91.24 to 93.64 (published 92.44 ± 1.20).
- Enhancement on DermaMNIST: balanced accuracy must rise over the baseline, with a 95% bootstrap confidence interval that excludes 0, while accuracy falls by no more than 0.03.

A miss will be reported as a miss. The [design document](docs/superpowers/specs/2026-12-25-paper-reproduction-design.md) defines the IoU used here.

## Datasets

The datasets are not included in the repository.

| Dataset | Source | Use | Local path |
|---|---|---|---|
| DermaMNIST | [Zenodo](https://zenodo.org/records/10519652) | reproduction (decides pass or miss) and enhancement | `data/dermamnist.npz` |
| BloodMNIST | [Zenodo](https://zenodo.org/records/10519652) | reproduction (reported only) | `data/bloodmnist.npz` |
| BreastMNIST | [Zenodo](https://zenodo.org/records/10519652) | reproduction (reported only) | `data/breastmnist.npz` |
| Nuclei, BBBC038 `stage1_train` | [Broad Institute](https://data.broadinstitute.org/bbbc/BBBC038/) | UNet++ and U-Net | `data/nuclei/stage1_train.zip` |

The project covers 3 of the 18 MedMNIST datasets and 1 of the 6 UNet++ datasets.

## Tools

Python 3.12 with uv, PyTorch, MLflow for local run tracking, pytest and ruff. GitHub Actions is planned. Setup, training and evaluation commands will be added here together with the code.

## Documents

- [Design](docs/superpowers/specs/2026-12-25-paper-reproduction-design.md)
- [Plan](docs/superpowers/plans/2026-12-25-paper-reproduction.md)
- [Workflow](docs/WORKFLOW.md)

## Credits

The ResNet-18 model will follow the official [MedMNIST experiments repository](https://github.com/MedMNIST/experiments) (Apache-2.0).

For research and teaching use only. Not for clinical use.
