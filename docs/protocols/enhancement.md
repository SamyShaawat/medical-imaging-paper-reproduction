# Protocol: class-imbalance enhancement (DermaMNIST)

Fixed on 2026-12-25, before any full training run.

Background: [design](../design.md), section 6. Base settings: [MedMNIST baseline](medmnist.md).

Question: does handling the class imbalance raise balanced accuracy without losing much overall accuracy?

## Configurations

| Arm | tau | Augmentation | Run name (`s` = seed) |
|-----|-----|--------------|-----------------------|
| E0 (baseline) | 0 | No | `dermamnist_tau0_noaug_s` |
| E1 | 0.5 | No | `dermamnist_tau0.5_noaug_s` |
| E1 | 1.0 | No | `dermamnist_tau1_noaug_s` |
| E2 (ablation) | 0 | Yes | `dermamnist_tau0_aug_s` |
| E3 | 0.5 | Yes | `dermamnist_tau0.5_aug_s` |
| E3 | 1.0 | Yes | `dermamnist_tau1_aug_s` |

## Settings

| Setting | Value | Source |
|---------|-------|--------|
| Model, optimiser, batch, epochs, schedule, normalisation | As in the [baseline](medmnist.md) | Paper and official repository (design, section 5) |
| Logit-adjusted cross-entropy | During training, add tau x log(train class prior) to the logits; validation and test use unadjusted logits | Menon et al., 2021 (logit adjustment); design, section 6.2 |
| tau | 0.5 or 1.0 | Our choice |
| Sampling | Natural, no balanced sampler | Our choice |
| Augmentation | Per image: horizontal flip (p = 0.5), vertical flip (p = 0.5), rotation by 0, 90, 180 or 270 degrees (uniform) | Our choice |
| Checkpoint | Best validation balanced accuracy, for all six configurations, including E0 | Our choice |

Logit adjustment is an existing technique. The work here is applying it to this benchmark, evaluating it with metrics the benchmark does not report, and the ablation.

## Seeds

0, 1, 2, 3, 4 for each configuration (30 runs). The E0 runs with seeds 0-2 are the baseline reproduction runs, reused; seeds 3 and 4 are added.

If the grid is incomplete when the compute budget ends, use seeds 0 to k-1 that are complete for all six configurations. With k below 3 there is no confirmatory test. `SEEDS` in the commands below is then `range(k)`, and the test loop covers the same seeds.

## Choosing the proposed configuration (validation only)

- Candidates: the four configurations with tau > 0 (E1 and E3).
- Values: the mean over the seeds of validation balanced accuracy and accuracy of the `bacc` checkpoints.
- Rule (`select_config`): the highest mean validation balanced accuracy among candidates whose mean validation accuracy is no more than 0.03 below E0. If none qualifies, the highest balanced accuracy, and success criterion 2 is then expected to fail.
- The rare classes have only 12 and 14 validation images, so this ranking is noisy.
- The choice is committed before any enhanced configuration is tested.

## Success criteria

Both are needed:

1. The mean paired gain in test balanced accuracy over E0 is above 0, with a 95% bootstrap confidence interval that excludes 0.
2. Mean test accuracy falls by no more than 0.03 against E0.

Only the chosen configuration gets this confirmatory test. The others are descriptive. A failed enhancement is reported as such.

## Metrics

- Primary: test balanced accuracy, the unweighted mean of the per-class recalls.
- Secondary: per-class recall; macro F1 (unweighted mean of per-class F1); AUC (one-vs-rest, averaged over classes); accuracy; confusion matrix.
- Confidence interval (`paired_bootstrap`): two-level percentile bootstrap, 10000 replicates, random seed 0. Each replicate resamples the training seeds and the test images with replacement; the statistic is the balanced accuracy of the chosen configuration minus that of E0, paired by seed and image. The gain of each seed is also shown.

## Commands

Run from the repository root with committed code.

1. Train all configurations (skips finished runs):

```bash
bash scripts/run_medmnist.sh
```

2. Choose on validation, then commit `results/medmnist/selection.json`:

```bash
uv run --no-sync python - <<'PY'
import json
from pathlib import Path

import numpy as np

from medmnist_repro.stats import select_config

SEEDS = range(5)
out = Path("results/medmnist")
configs = ["tau0_noaug", "tau0.5_noaug", "tau1_noaug", "tau0.5_aug", "tau1_aug"]
val = {}
for config in configs:
    runs = [
        json.loads((out / f"dermamnist_{config}_s{s}_val.json").read_text())["metrics"]["bacc"]
        for s in SEEDS
    ]
    val[config] = {k: float(np.mean([r[k] for r in runs])) for k in ("acc", "bacc")}
chosen = select_config(val, "tau0_noaug")
with (out / "selection.json").open("x") as file:
    json.dump({"chosen": chosen, "validation_means": val}, file, indent=2)
print(chosen)
PY
```

3. Only after that commit, test all six configurations:

```bash
for config in tau0_noaug tau0_aug tau0.5_noaug tau0.5_aug tau1_noaug tau1_aug; do
  for seed in 0 1 2 3 4; do
    uv run --no-sync python -m medmnist_repro.evaluate \
      --run "dermamnist_${config}_s${seed}" --select bacc
  done
done
```

4. Confirmatory test of the chosen configuration against E0:

```bash
uv run --no-sync python - <<'PY'
import json
from pathlib import Path

import numpy as np

from medmnist_repro.stats import paired_bootstrap

SEEDS = range(5)
out = Path("results/medmnist")
chosen = json.loads((out / "selection.json").read_text())["chosen"]


def load(config):
    files = [np.load(out / f"dermamnist_{config}_s{s}_bacc_test.npz") for s in SEEDS]
    y = files[0]["y_true"]
    return y, np.stack([f["y_score"].argmax(1) for f in files])


y, new = load(chosen)
_, base = load("tau0_noaug")
result = paired_bootstrap(y, new, base, n_boot=10000, seed=0)
result["chosen"] = chosen
result["accuracy_change"] = float((new == y).mean() - (base == y).mean())
result["criterion_1"] = result["gain"] > 0 and result["lo"] > 0
result["criterion_2"] = result["accuracy_change"] >= -0.03 - 1e-9
with (out / "enhancement.json").open("x") as file:
    json.dump(result, file, indent=2)
print(result)
PY
```

## Deviations from the paper

The paper has no imbalance handling; arms E1-E3 are additions to its baseline. Other differences:

| Paper | Here |
|-------|------|
| Reports AUC and accuracy | Also balanced accuracy, macro F1, per-class recall and confusion matrix |
| Model selection by validation AUC | Selection by validation balanced accuracy, for every arm including E0 |
| States there is "no severe class imbalance" in its datasets | The DermaMNIST training counts (80 to 4693 images per class) contradict this |

## Known limitation

HAM10000, the source of DermaMNIST, has several photos of some lesions, and MedMNIST splits by image. The same lesion therefore appears in both training and test data: 886 test images share a lesion with the training set (Abhishek et al., Scientific Data 2025, arXiv 2401.14497, section 2.1.1).

With only five seeds, and repeated lesions treated as independent images, the confidence interval is probably somewhat too narrow. A lower bound just above 0 should be read with caution.

## Results

The choice (tau 0.5 with augmentation) was committed in `2f70d4f`, before the enhanced configurations were tested.

| Configuration | Balanced accuracy | Accuracy | AUC | Macro F1 |
| --- | --- | --- | --- | --- |
| E0 baseline | 0.5076 ± 0.0233 | 0.7349 ± 0.0115 | 0.8980 ± 0.0078 | 0.5103 ± 0.0228 |
| E1, tau 0.5 | 0.5403 ± 0.0185 | 0.6961 ± 0.0295 | 0.8986 ± 0.0123 | 0.4926 ± 0.0293 |
| E1, tau 1 | 0.5256 ± 0.0171 | 0.6514 ± 0.0555 | 0.8947 ± 0.0116 | 0.4488 ± 0.0288 |
| E2, augmentation | 0.5518 ± 0.0140 | 0.7611 ± 0.0080 | 0.9299 ± 0.0054 | 0.5611 ± 0.0124 |
| **E3, tau 0.5 and augmentation (chosen)** | 0.6095 ± 0.0121 | 0.7470 ± 0.0048 | 0.9305 ± 0.0031 | 0.5697 ± 0.0135 |
| E3, tau 1 and augmentation | 0.6168 ± 0.0186 | 0.6989 ± 0.0063 | 0.9230 ± 0.0072 | 0.5255 ± 0.0128 |

Chosen configuration against E0: balanced accuracy gain +0.1018, 95% bootstrap interval +0.0564 to +0.1477; accuracy change +0.0122. Test set, mean ± sample sd over 5 seeds.

Verdict: **success**. Both criteria are met.

Augmentation alone reaches a balanced accuracy of 0.5518, so it accounts for part of the gain over E0 (0.5076). Tau 1 with augmentation scored slightly higher on test balanced accuracy (0.6168) with lower accuracy (0.6989); it was not the chosen configuration and has no confirmatory test. The limitation above still applies.
