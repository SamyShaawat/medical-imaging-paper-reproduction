# Protocol: MedMNIST v2 baseline (ResNet-18, 28 px)

Fixed on 2026-12-25, before any full training run.

Reproduction of the ResNet-18 (28) rows of MedMNIST v2 (Yang et al., Scientific Data, 2023; arXiv 2110.14795). Background: [design](../design.md), section 5. The official code is `github.com/MedMNIST/experiments` (Apache-2.0).

## Settings

| Setting | Value | Source |
|---------|-------|--------|
| Datasets | DermaMNIST, BloodMNIST, BreastMNIST, official train/validation/test splits (`data/{dataset}.npz`) | Paper (design, section 5) |
| Model | ResNet-18, 3x3 first convolution, no max-pool | Official code `models.py` |
| Initialisation | Random | Paper and official repository (design, section 5) |
| Loss | Cross-entropy | Paper and official repository (design, section 5) |
| Optimiser | Adam, learning rate 0.001 | Paper and official repository (design, section 5) |
| Batch size | 128 | Paper and official repository (design, section 5) |
| Epochs | 100 | Paper and official repository (design, section 5) |
| Schedule | Learning rate x0.1 at epochs 50 and 75 | Paper and official repository (design, section 5) |
| Normalisation | Scale to 0-1, then mean 0.5, std 0.5 | Paper and official repository (design, section 5) |
| Augmentation | None | Paper and official repository (design, section 5) |
| Input channels | 3 (DermaMNIST, BloodMNIST), 1 (BreastMNIST) | Official training script default |
| Logit adjustment | tau = 0 (off) | Baseline definition |
| Model selection | Epoch with the best validation AUC | Paper and official repository (design, section 5) |
| Checkpoints per run | Best validation AUC (used here) and best validation balanced accuracy (used by the [enhancement](enhancement.md)) | Our choice |
| Precision | Full precision | Our choice |

## Targets and pass rule

| Dataset | AUC | ACC | Accepted AUC | Accepted ACC | Role |
|---------|-----|-----|--------------|--------------|------|
| DermaMNIST | 0.917 | 0.735 | 0.917 ± 0.02 | 0.735 ± 0.02 | Decides the pass |
| BloodMNIST | 0.998 | 0.958 | 0.998 ± 0.02 | 0.958 ± 0.02 | Reported, does not decide |
| BreastMNIST | 0.901 | 0.863 | 0.901 ± 0.02 | 0.863 ± 0.02 | Reported, does not decide |

Targets are the published ResNet-18 (28) values.

Pass: the mean over seeds on DermaMNIST is within ±0.02 of both the published AUC and the published ACC. BreastMNIST has only 156 test images, so 0.02 in accuracy is about 3 images.

The tolerance does not change after results are seen, and a miss is reported.

## Seeds

0, 1, 2 for each of the three datasets (9 runs).

A failed or interrupted run is resumed or rerun with the same seed, never replaced by another seed. The MedMNIST script runs first, then the UNet++ script.

The verdict needs all three DermaMNIST seeds; otherwise it is "not determined".

## Metrics

- AUC: `getAUC` of the `medmnist` package. Multi-class: one-vs-rest ROC AUC of each class, averaged over classes. Binary: ROC AUC of the positive class.
- ACC: `getACC` of the `medmnist` package. Fraction of images whose highest-scoring class (binary: score above 0.5) is the true class.
- Also written to the result files: balanced accuracy (mean per-class recall), macro F1 (unweighted mean of per-class F1), per-class recall, confusion matrix.

## Commands

Run from the repository root with committed code. A run with a non-default `--epochs` gets `_pilot` appended to its name, so a trial can never take an official name.

Training (also covers the enhancement grid; skips finished runs):

```bash
bash scripts/run_medmnist.sh
```

One baseline run:

```bash
uv run --no-sync python -m medmnist_repro.train --dataset dermamnist --tau 0 --seed 0
```

Test, once per run, after training:

```bash
for dataset in dermamnist breastmnist bloodmnist; do
  for seed in 0 1 2; do
    uv run --no-sync python -m medmnist_repro.evaluate \
      --run "${dataset}_tau0_noaug_s${seed}" --select auc
  done
done
```

## Deviations from the paper

The training settings above follow the paper and the official repository. The differences are:

| Paper / official code | Here |
|-----------------------|------|
| Official training script | Our own PyTorch scripts, with the same settings |
| Grey images are converted to three channels (the official script does this only with `--as_rgb`) | One channel for BreastMNIST |
| One selected checkpoint | A second checkpoint (best validation balanced accuracy) is also saved; it does not affect this reproduction |

Note added on 2026-12-27, after the results: the official splits contain a few exact duplicates. 5 of the 3421 BloodMNIST test images and 1 of the 156 BreastMNIST test images are pixel-identical to a training image. DermaMNIST, which decides the pass, has none. The splits were used unchanged.

## Results

| Dataset | Measure | Published | Ours (mean ± sd) | Target range | Result | Role |
| --- | --- | --- | --- | --- | --- | --- |
| DermaMNIST | AUC | 0.917 | 0.9115 ± 0.0050 | 0.897 to 0.937 | pass | decides |
| DermaMNIST | accuracy | 0.735 | 0.7377 ± 0.0070 | 0.715 to 0.755 | pass | decides |
| BloodMNIST | AUC | 0.998 | 0.9974 ± 0.0002 | 0.978 to 1.000 | pass | reported only |
| BloodMNIST | accuracy | 0.958 | 0.9579 ± 0.0043 | 0.938 to 0.978 | pass | reported only |
| BreastMNIST | AUC | 0.901 | 0.9213 ± 0.0098 | 0.881 to 0.921 | miss | reported only |
| BreastMNIST | accuracy | 0.863 | 0.8761 ± 0.0133 | 0.843 to 0.883 | pass | reported only |

Verdict (DermaMNIST, both measures): **pass**. Test set, mean ± sample sd over seeds 0 to 2.

Both DermaMNIST values are inside the fixed range. BreastMNIST AUC (0.9213) is just above its upper limit of 0.921, which counts as a miss; it is reported only and does not change the verdict.
