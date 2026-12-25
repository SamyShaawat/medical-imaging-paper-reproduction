# Paper Reproduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproduce MedMNIST v2 (ResNet-18, 28 px) and UNet++ (nuclei), enhance the first on DermaMNIST, review four papers, and publish report, slides and a public repository by Monday 2026-12-28.

**Architecture:** Two small independent PyTorch packages (`medmnist_repro`, `unetpp`) and one shared module (`runlog`) that writes every result as JSON. Training scripts write to `checkpoints/` and `results/`. Tables, figures, notebooks, report and slides only read `results/`.

**Tech Stack:** Python 3.12 (uv), PyTorch, torchvision, medmnist, numpy, scikit-learn, pillow, matplotlib, pytest, jupyter, ruff, mlflow.

**Spec:** `docs/superpowers/specs/2026-12-25-paper-reproduction-design.md`. Process: `docs/WORKFLOW.md`.

## Global Constraints

- Git root is the `biomedical-image-classification-segmentation/` folder. Its parent path contains spaces: quote it.
- GPU: GTX 1650 Ti, 4 GB. One training job at a time.
- Gitignored: `data/`, `checkpoints/`, `papers/`, `.venv/`, `/WORKFLOW.md` (root only; it holds another project's private server details), `/Biomedical Image Classification and Segmentation.pdf`, `mlflow.db`, `mlruns/`, `mlartifacts/`.
- `results/*.json` stays the only source for reported numbers. MLflow is only for viewing and comparing runs.
- Test data is used once per locked configuration. All choices use validation only.
- Full runs start from a clean git tree. A result file is never overwritten.
- The first locked result is the verdict. Later reruns are exploratory.
- Conventional commits. **Never a Claude or AI co-author:** no `Co-Authored-By` trailer and no "Generated with" line in any commit, PR or README.
- The public GitHub repository exists from the start. Push only finished, reviewed tasks, on a branch with a pull request to `dev`; never push to `dev` directly. Report and slides are pushed after the student's OK (Task 12).
- Smallest code that works. The student must be able to explain every line.

## Review Focus

1. **NaN loss in mixed precision** (known on GTX 16-series cards): training stops with a clear error, never saves a NaN result. Test in Task 5.
2. **Interrupted run:** rerunning the same command resumes from the last epoch and ends with one result file. Test in Tasks 2 and 5.
3. **Nuclei images of different sizes, some not on the patch grid:** the prediction has exactly the input's height and width. Test in Task 3.
4. **RGBA and greyscale PNGs:** both load as 3 channels, without alpha. Test in Task 3.
5. **Rerunning a finished experiment:** refused with a message, old file unchanged. Test in Task 1.

## Files

```
pyproject.toml, uv.lock, .gitignore, README.md
.github/workflows/ci.yml          lint and tests
src/runlog.py                     seeds, JSON result writer
src/medmnist_repro/model.py       ResNet-18, 28 px variant
src/medmnist_repro/loss.py        class log prior, logit-adjusted cross-entropy
src/medmnist_repro/train.py       one run: train, two checkpoints, validation scores
src/medmnist_repro/evaluate.py    test one checkpoint, save predictions
src/medmnist_repro/stats.py       selection rule, two-level bootstrap
src/unetpp/data.py                load, split, pad, patch, stitch
src/unetpp/models.py              U-Net, UNet++
src/unetpp/metrics.py             loss, pooled mean IoU, Dice
src/unetpp/train.py, evaluate.py
scripts/make_tables.py            all tables and figures from results/
video/                            demo video (HyperFrames source)
tests/test_runlog.py, test_medmnist.py, test_unetpp.py
docs/slices/01-medmnist.md, 02-enhancement.md, 03-unetpp.md    protocol sheets
```

## Deadline targets

| By end of | Done |
|---|---|
| Fri 25 Dec | Tasks 1-6: code, pilot, protocols locked, first full runs started |
| Sat 26 Dec | Task 7 finished, Task 8 running, Task 9 reviews drafted |
| Sun 27 Dec | Task 8 finished, Tasks 9-10 finished, then Task 11 (video) |
| Mon 28 Dec | Task 11 if not finished (morning), then Task 12: student read-through, publish, submit |

If the pilot shows the runs do not fit before Sunday noon, reduce in this order, **before** locking: (1) a fixed random number of training patches per epoch, the same for all three UNet++ arms; (2) drop BloodMNIST and BreastMNIST to 1 seed; (3) deep supervision arm to 1 seed. Never drop seeds from the deciding arms. Record each reduction as a deviation.

---

### Task 1: Repository, environment, result writer

**Files:** Create `.gitignore`, `pyproject.toml`, `src/runlog.py`, `tests/test_runlog.py`, `.github/workflows/ci.yml`, `README.md` (title and one paragraph for now). Modify the design doc.

**Interfaces — produces:**
- `set_seed(seed: int) -> None` (python, numpy, torch, cuda)
- `save_result(path: Path, config: dict, metrics: dict, allow_dirty: bool = False) -> None`; JSON keys `config`, `metrics`, `commit`, `dirty`, `versions`, `finished_at`; `config` must contain `seed`
- `check_can_run(path, allow_dirty=False)`: called when training starts and again when saving; only uncommitted changes in `src/`, `pyproject.toml` and `uv.lock` count as dirty

- [x] **Step 1:** Write `.gitignore` with the Global Constraints list. Then `git init -b main`, `git add -A`, and run `git status --short`. Expected: neither the root `WORKFLOW.md` nor the PDF is listed; `docs/WORKFLOW.md` is. Commit `docs: add design, plan and workflow`.
- [x] **Step 2:** In the design doc set the status to "Approved 2026-12-25" and replace section 12 with the answers: deadline Monday 2026-12-28, solo, `biomedical-image-classification-segmentation`, public.
- [ ] **Step 3:** Write `pyproject.toml`: Python `==3.12.*`, the Tech Stack packages, pytest and ruff as dev dependencies, `src` layout importable in tests. Run `uv sync`, then `uv run python -c "import torch; print(torch.cuda.is_available())"`. Expected: `True`.
- [ ] **Step 4:** Failing tests: `test_writes_seed_commit_versions` (all keys present, `config["seed"] == 0`), `test_refuses_overwrite` (second call raises `FileExistsError`, file bytes unchanged), `test_refuses_dirty_tree` (raises `RuntimeError` in a dirty temporary git repo unless `allow_dirty=True`), `test_requires_seed` (raises `KeyError`), `test_refuses_nan` (a NaN metric raises `ValueError` and writes no file).
- [ ] **Step 5:** Implement `runlog.py`, run `uv run pytest`, expected PASS. Commit `feat: add environment and result writer`.
- [ ] **Step 6:** Write `.github/workflows/ci.yml`: on every pull request and on pushes to `dev`, run `uv sync --locked`, `uv run ruff check .`, `uv run pytest`. CPU only, no datasets, no training; tests use synthetic data. Check: the CI run on the pull request passes. Then it becomes a required check on `dev`. Commit `ci: add lint and tests`.

### Task 2: MedMNIST training, evaluation, enhancement loss

**Files:** Create `src/medmnist_repro/{model,loss,train,evaluate,stats}.py`, `tests/test_medmnist.py`.

**Interfaces — consumes:** `set_seed`, `save_result`. **Produces:**
- `ResNet18(in_channels: int, num_classes: int) -> nn.Module` (3x3 stem, no max-pool; follow the official `models.py`, credit it and its Apache-2.0 licence in the docstring)
- `class_log_prior(labels: Tensor, num_classes: int) -> Tensor`
- `logit_adjusted_ce(logits, targets, log_prior, tau: float) -> Tensor`; `tau=0` is plain cross-entropy
- CLI `python -m medmnist_repro.train --dataset {dermamnist,bloodmnist,breastmnist} --tau 0|0.5|1.0 [--augment] --seed N [--epochs 100] [--limit N] [--allow-dirty]`
- Run name `{dataset}_tau{tau}_{aug|noaug}_s{seed}`, with the suffix `_limit{N}` for a `--limit` run; checkpoints `checkpoints/{run}/{last,auc,bacc}.pt`; validation metrics of both checkpoints in `results/medmnist/{run}_val.json`
- CLI `python -m medmnist_repro.evaluate --run NAME --select auc|bacc` writes `results/medmnist/{run}_{select}_test.json` and `.npz` with `y_true`, `y_score`
- MLflow, local: tracking URI `sqlite:///mlflow.db` in the repository root, experiment `medmnist`, MLflow run name equal to our run name. Log the config as parameters, training loss and validation metrics per epoch (`step=epoch`), the final validation metrics and the git commit as a tag; no model weights, no test metrics. The MLflow run id is stored in `last.pt`, so a resumed run continues the same MLflow run. Set `MLFLOW_DISABLE_TELEMETRY=true` before mlflow is imported. Tests use a temporary tracking database, never the real one
- `select_config(val: dict[str, dict[str, float]], baseline: str, max_drop: float = 0.03) -> str`; inner keys `bacc`, `acc`
- `paired_bootstrap(y, pred_new, pred_base, n_boot=10000, seed=0) -> dict` with `gain`, `lo`, `hi`, `per_seed`; predictions shaped `[seeds, images]`; each replicate resamples seeds and images, both arms sharing the same draw

Fixed values: Adam lr 0.001, batch 128, lr x0.1 at epochs 50 and 75, mean 0.5, std 0.5, best epoch by validation. Augmentation: random horizontal flip, vertical flip, rotation by a multiple of 90 degrees. AUC and accuracy come from `medmnist.evaluator`. BreastMNIST uses 1 channel.

- [ ] **Step 1:** Failing tests:
  - `test_resnet_shapes`: `ResNet18(3, 7)` on `[2, 3, 28, 28]` gives `[2, 7]`
  - `test_tau_zero_is_plain_ce`: equals `F.cross_entropy` within 1e-6
  - `test_adjustment_favours_rare_class`: equal logits, prior `[0.9, 0.1]`, tau 1: loss for the rare class equals `-log(0.1)`, for the common class `-log(0.9)`
  - `test_select_config_respects_drop`: base acc 0.74; A bacc 0.60 acc 0.70; B bacc 0.55 acc 0.72 gives B; with no candidate inside the limit, gives A
  - `test_bootstrap_identical_is_zero`: gain, lo and hi are all 0
  - `test_bootstrap_detects_clear_gain`: perfect predictions against always-class-0 gives `lo > 0`
  - `test_resume`: train 1 epoch then rerun for 2 with `--limit 64`; the epoch counter reaches 2 and one val JSON exists; the resumed run has one MLflow run with one loss value per epoch
- [ ] **Step 2:** Implement, run `uv run pytest tests/test_medmnist.py`, expected PASS.
- [ ] **Step 3:** Overfit check: `--limit 10`, no augmentation, on the GPU. Expected: training accuracy 1.0.
- [ ] **Step 4:** Commit `feat(medmnist): add training, evaluation and enhancement loss`.

### Task 3: Nuclei data and metrics

**Files:** Create `src/unetpp/{data,metrics}.py`, `tests/test_unetpp.py`.

**Interfaces — produces:**
- `load_case(case_dir: Path) -> tuple[np.ndarray, np.ndarray]`: float32 `[H,W,3]` in 0-1, uint8 `[H,W]` union of all masks
- `split_ids(ids: list[str], seed: int = 0) -> tuple[list, list, list]`: sorts first, sizes 335/134/201
- `pad_to_grid(a, patch=96, stride=32) -> np.ndarray`: reflect padding, bottom and right only
- `extract_patches(a, patch=96, stride=32) -> np.ndarray`
- `predict_image(model, image, stride=16, batch=64) -> np.ndarray`: probabilities `[H,W]`, overlaps averaged, padding cropped; averages sigmoid outputs when the model returns several
- `bce_dice_loss(logits, target) -> Tensor`: `0.5*BCE + (1 - soft Dice)`, Dice over the flattened batch with smooth 1
- `class PooledMetrics` with `update(prob, target)` and `compute() -> dict`, keys `mean_iou`, `dice`, `fg_iou`

`mean_iou`: for thresholds 0.50 to 0.95 in steps of 0.05, prediction is `prob > t`; pool counts over all pixels; average background IoU and nucleus IoU; then average over the 10 thresholds. `dice` and `fg_iou` use 0.5.

- [ ] **Step 1:** Download `stage1_train.zip` (BBBC038) into `data/nuclei/`. Expected: 670 case folders.
- [ ] **Step 2:** Failing tests:
  - `test_split_disjoint_and_sized`: 335/134/201, no overlap, same result for shuffled input
  - `test_loads_rgba_and_grey`: temporary RGBA and greyscale PNGs both give `[H,W,3]`; two masks become their union
  - `test_predict_keeps_size`: a dummy model on 256x256, 360x360, 80x130 and 520x696 returns the same height and width
  - `test_stitching_is_identity`: a model that returns the logit of its first channel gives that channel back within 1e-4
  - `test_metrics_by_hand`: 4 pixels, target `[1,1,0,0]`, prob `[1,0,0,0]`: `fg_iou` 0.5, `dice` 2/3, `mean_iou` (0.5 + 2/3)/2
  - `test_metric_thresholds`: target `[1,0]`, prob `[0.72,0]`: `mean_iou` 0.625 (five thresholds give 1.0, five give 0.25)
  - `test_loss_perfect_is_near_zero`: confident correct logits give a loss below 0.01
- [ ] **Step 3:** Implement, run the tests, expected PASS. Commit `feat(unetpp): add nuclei data and metrics`.

### Task 4: U-Net and UNet++

**Files:** Create `src/unetpp/models.py`; extend `tests/test_unetpp.py`.

**Interfaces — produces:** `UNet(in_ch=3)` and `UNetPP(in_ch=3, deep_supervision=False)`; both return `list[Tensor]` of logits `[B,1,H,W]`: one item, or four with deep supervision.

Widths 32-64-128-256-512. Node: two 3x3 convolutions with ReLU, no batch norm. Down: 2x2 max-pool. Up: 2x2 transposed convolution. Node `X[i][j]` receives all `X[i][0..j-1]` plus the upsampled `X[i+1][j-1]`. Output: 1x1 convolution.

- [ ] **Step 1:** Failing tests: `test_param_counts` (within 5% of 7.8M and 9.0M; print the exact values, 7.76M and 9.04M expected), `test_output_shapes` (input `[2,3,96,96]`; 1, 1 and 4 outputs), `test_every_parameter_gets_gradient` (all three variants).
- [ ] **Step 2:** Implement, run the tests, expected PASS. Commit `feat(unetpp): add U-Net and UNet++`.

### Task 5: UNet++ training and evaluation

**Files:** Create `src/unetpp/{train,evaluate}.py`; extend `tests/test_unetpp.py`.

**Interfaces — produces:**
- CLI `python -m unetpp.train --arch {unet,unetpp,unetpp_ds} --seed N [--batch B] [--amp] [--patches-per-epoch N] [--epochs 100] [--limit-images N] [--allow-dirty]`; run name `{arch}_s{seed}`, with the suffix `_limit{N}` for a `--limit-images` run; `checkpoints/{run}/{last,best}.pt`; `results/unetpp/{run}_val.json`
- CLI `python -m unetpp.evaluate --run NAME` writes `results/unetpp/{run}_test.json` with the three pooled metrics and per-image Dice
- MLflow logging in training as in Task 2, with experiment `unetpp`
- `check_finite(loss: Tensor) -> None`: raises `FloatingPointError`

Adam 3e-4. The deep supervision loss is the sum over the four outputs. Best checkpoint: lowest validation loss on stride-32 patches. Patience 10. No augmentation (the paper states none).

- [ ] **Step 1:** Failing tests: `test_check_finite_raises` on NaN; `test_resume` as in Task 2 with `--limit-images 4`; the resumed run has one MLflow run with one loss value per epoch; `test_eval_uses_only_test_ids` (ids in the JSON equal the test split).
- [ ] **Step 2:** Implement, run all tests, expected PASS.
- [ ] **Step 3:** Overfit check with `--limit-images 10`. Expected: training Dice above 0.95. Look at 3 predicted masks.
- [ ] **Step 4:** Commit `feat(unetpp): add training and evaluation`.

### Task 6: Pilot and protocol lock

**Files:** Create `docs/slices/01-medmnist.md`, `02-enhancement.md`, `03-unetpp.md`, `results/pilot.json`.

- [ ] **Step 1:** Measure on the GPU: seconds per epoch and peak memory for DermaMNIST (batch 128) and for all three UNet++ arms (largest batch from 64, 32, 16, 8 that fits every arm). Run each UNet++ arm for 200 steps with and without `--amp`; use mixed precision only if no NaN appears and the losses agree within 5%.
- [ ] **Step 2:** Write the projected total hours into `results/pilot.json`. Apply the reduction order above if needed.
- [ ] **Step 3:** Fill the three protocol sheets: every setting with its source (paper table, official file, or "our choice"), targets, pass rule, seeds, deviations. Values come from the spec.
- [ ] **Step 4:** A fresh `ecc:mle-reviewer` reads the spec, sheets and code for leakage and unfair comparison. Record findings and decisions in the sheets. Fix confirmed ones.
- [ ] **Step 5:** Commit the sheets alone: `docs: lock protocols before training`. No full run starts before this commit.

### Task 7: MedMNIST runs and enhancement

- [ ] **Step 1:** Train DermaMNIST, BloodMNIST and BreastMNIST, tau 0, no augmentation, seeds 0-2. Evaluate with `--select auc`. Compare DermaMNIST means with 0.917 and 0.735, ±0.02. Record pass or miss in sheet 01.
- [ ] **Step 2:** Train the enhancement grid on DermaMNIST: tau 0, 0.5, 1.0, each with and without `--augment`, seeds 0-4 (30 runs, 3 already done).
- [ ] **Step 3:** Run `select_config` on the validation means of the four tau > 0 configurations. Commit the choice in sheet 02 **before** any enhanced configuration is tested.
- [ ] **Step 4:** Evaluate all configurations with `--select bacc`. Run `paired_bootstrap` for the chosen one against E0. Record both success criteria.
- [ ] **Step 5:** Look at the confusion matrices and learning curves. Write what they show in the sheets. Commit `feat(medmnist): add results`.

### Task 8: UNet++ runs

- [ ] **Step 1:** Train `unet`, `unetpp`, `unetpp_ds`, seeds 0-2, ordered by seed so that every arm has a result early.
- [ ] **Step 2:** Evaluate each run once. Compare `unetpp` mean `mean_iou` with 91.24-93.64. Report the U-Net and deep supervision arms, and Dice against 83.64±2.97 and 90.14±3.82.
- [ ] **Step 3:** View 6 test predictions beside the ground truth, including the worst one. Record verdict and notes in sheet 03. Commit `feat(unetpp): add results`.

### Task 9: Four paper reviews (runs while Tasks 7-8 train)

**Files:** Create `docs/reviews/{medmnist-v2,unetpp,nnunet,unet-review}.md`, `docs/reviews/references.bib`.

- [ ] **Step 1:** Get the full text of nnU-Net and R7 from open sources into `papers/`. Read all four in full.
- [ ] **Step 2:** Write each review with the eight headings of spec section 9. Every number carries its table or page. MedMNIST weaknesses include the class imbalance and the same-lesion question (6.6; cite only evidence that was opened). UNet++ weaknesses include the undefined IoU and the F1 below IoU.
- [ ] **Step 3:** Check every citation against its source. Run `humanizer`. Commit `docs: add four paper reviews`.

### Task 10: Tables, notebooks, report, slides

**Files:** Create `scripts/make_tables.py`, `notebooks/{medmnist,unetpp}_demo.ipynb`, `docs/report/report.{docx,pdf}`, `docs/slides/slides.pptx`; complete `README.md`.

- [ ] **Step 1:** `make_tables.py` reads `results/` only and writes to `results/tables/` and `results/figures/`: published against ours for both papers, enhancement table, per-class recall chart, confusion matrices, prediction examples. A missing result file is an error, not a blank cell.
- [ ] **Step 2:** The notebooks load saved results, explain the method briefly and show examples. No training. `uv run jupyter nbconvert --execute` must succeed on both.
- [ ] **Step 3:** Report (Word and PDF): introduction, four reviews, implementation 1, enhancement, implementation 2, discussion, references. Render it to images and look at every page.
- [ ] **Step 4:** Slides, about 15: problem, papers, MedMNIST method and results, enhancement, UNet++ method and results, two discussion papers, lessons, with speaker notes. Render and look at every slide.
- [ ] **Step 5:** README: what, setup, data download, the exact command for each result, the MLflow viewer (`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`), results tables, credits and licences. Trace every number in report, slides and README to `results/` or a paper table. Commit `docs: add report, slides and notebooks`.

### Task 11: Demo video (HyperFrames)

The video comes after the report and slides and is the first thing dropped if time runs short; it is not a course requirement.

**Files:** Create `video/` (HyperFrames source). The rendered MP4 is gitignored.

**Style:** screen-demo style of the student's reference (an Odoo Mates product video, 2:36), with our own colours and no third-party branding: title card with the project name and tag chips; numbered chapter cards ("04, chapter 4 of 8") with a progress bar; full-screen footage with slow zooms onto the part that matters; one short pill caption per step carrying the chapter number; a thin bottom bar with the project name; an end card with a checklist recap and the repository link. Structure follows the student's earlier project `alcotexa-contract-video` (intro, app and outro compositions; soft click, whoosh and chime sounds with a credits file).

- [ ] **Step 1:** Chapters, about 2 to 2.5 minutes, 1920x1080, 30 fps: the problem; the four papers; MedMNIST data and model; our result against the published one; the enhancement on DermaMNIST; UNet++ data and model; predicted masks beside the ground truth; code, tests and CI. The student picks the storyline before building.
- [ ] **Step 2:** Record or capture real material only: the notebooks, terminal runs, figures from `results/figures/`, the CI page. Every number shown comes from `results/` or a paper table. A miss is shown as a miss.
- [ ] **Step 3:** Build, run the HyperFrames check and look at a frame from every chapter. The student approves the preview, then render.
- [ ] **Step 4:** Commit the source as `feat(video): add demo video`. Publishing the MP4 anywhere needs the student's OK.

### Task 12: Final review and publishing

- [ ] **Step 1:** Fresh `ecc:python-reviewer` (code) and `ecc:mle-reviewer` (method) read the whole repository. Fix or answer each finding.
- [ ] **Step 2:** Search the full git history for the root `WORKFLOW.md`, private addresses, emails in files, datasets, PDFs of papers and weights, and run `git log --format=%B | grep -i -E "co-authored|generated with"`. Expected: none.
- [ ] **Step 3:** The student reads the report and slides and can explain each part.
- [ ] **Step 4:** After the student's OK, publish the final report and slides through a pull request to `dev` in the existing public repository `biomedical-image-classification-segmentation`.
- [ ] **Step 5:** Clone it into an empty folder and follow only the README: `uv sync`, `uv run pytest`, `uv run python scripts/make_tables.py`. Expected: all pass and the tables match.
