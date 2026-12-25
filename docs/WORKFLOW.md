# Workflow

MSc "AI in Medicine" project: reproduce two papers, discuss two more.

| Paper | Work |
|---|---|
| C13 MedMNIST v2 | review, implement, enhance |
| S4 UNet++ (nuclei) | review, implement |
| S1 nnU-Net | review only |
| R7 U-Net review | review only |

- Targets and tolerances: [design doc](superpowers/specs/2026-12-25-paper-reproduction-design.md).
- Setup: one 4 GB GPU, Python 3.12 through uv, PyTorch, pytest.
- Unit of work: a **slice**. A slice is not done until its gates are green.

## Slices

| # | Slice | Output | Done when |
|---|---|---|---|
| 00 | Repo, environment, pilot | project skeleton, CI, speed and memory numbers | tests run, CI passes, full runs fit the GPU and the time |
| 01 | MedMNIST baseline | code, result files, comparison table | pass or miss recorded per locked rule |
| 02 | Enhancement on DermaMNIST | enhanced model, baseline vs enhanced | locked success rule applied |
| 03 | UNet++ | code, result files, predicted masks | pass or miss recorded per locked rule |
| 04 | Four paper reviews (may run during training) | methods, results, improvements for each | writing gate passed |
| 05 | Report, demo notebooks, slides | documentation and presentation | notebooks run, writing gate passed |
| 06 | Demo video | demo video (extra) | student approved the preview, every number traced |
| 07 | Final check and submission | published repository | clean-clone check passed |

## Two tracks

- **Code slices** (00-03, 07): all steps.
- **Writing slices** (04, 05, 06): skip steps 3-5, use the writing gate (step 7).

## Test-set rule

> - Test data is used **once** per locked configuration.
> - All choices use **validation** only.
> - Split **by image** before cutting patches.

## 0. Read the paper first

- Read the paper and the official code for exact settings.
- Fill a protocol sheet `docs/slices/NN-<name>.md`: every setting and its source (paper page or table, official code file, or "our choice").
- Anything the paper does not say is marked "our choice".
- The student approves changes of scope.

## 1. Plan and lock

- Write targets, tolerance, metrics, seeds and success rule **before** training.
- Commit that file on its own.
- After results exist, tolerance and primary metric never change. A needed change is added as a dated note with the reason.
- Write the test plan before the code.

## 2. Plan review

- A fresh agent that has not seen our reasoning (`ecc:mle-reviewer`) checks leakage, unfair comparison and missing details.
- Record a findings table with a decision for each.

## 3. Implement

- Branch `slice/NN-name`.
- Smallest code that does the job.
- Tests first for: data split, metrics, loss, model shape and parameter count.
- Small commits, conventional messages, no AI co-author lines.
- **Sanity ladder** before any full run:
  1. one batch forward and backward;
  2. overfit about 10 images;
  3. one short epoch;
  4. pilot for time and memory;
  5. full runs.

## 4. Run

- One script call per run, with a fixed seed.
- Save config, commit id and package versions with the metrics as JSON in `results/`.
- Start from a clean git tree.
- Save checkpoints so an interrupted run resumes.
- Runs are also logged to local MLflow for comparison. Reported numbers come from `results/` only.
- One training job on the GPU at a time.
- Failed runs stay in the log. Never delete them silently.

## 5. Verify against the paper

- Table of published vs ours (mean and sd).
- Mark pass or miss against the locked rule.
- Look with your own eyes at predictions, the confusion matrix and learning curves, not only the numbers.
- On a miss, check in this order: metric definition, split, preprocessing, training length.
- Change one thing at a time. Decide on validation only.
- A miss that stays is reported as a miss, with the likely reason.
- The first locked result is the verdict. Later reruns are labelled exploratory.

## 6. Code and results review

- Fresh agents: `ecc:python-reviewer` for code, `ecc:mle-reviewer` for method.
- Give them the design doc and the diff, not our conclusions.
- Check each claim before acting on it.
- Record each finding as fixed, or kept with the reason.

## 7. Writing gate

- Every number traces to a `results/` file or to a page or table in the paper.
- Every citation is opened and checked.
- The paper is read in full, not from the abstract.
- Own words, no copied text.
- Figures are ours or credited.
- Humanizer pass.
- The student reads it and can explain every part without notes.

## 8. Merge and publish

- Tests pass and the slice doc is complete.
- Never push directly to `main` or `dev`. Push the slice branch and open a pull request.
- The pull request has a detailed description: what changed, why, how it was tested (commands and results), known limits or deviations.
- When the CI checks pass, merge with a merge commit; no separate approval is needed. If a check fails, fix the cause, wait for green, then merge. Never merge on red and never weaken a check to make it pass.
- The repository is public. Pushing the final report and slides needs the student's OK.
- Never commit datasets, paper PDFs, checkpoints, secrets, or the root `WORKFLOW.md` (it belongs to another project).
- Final check: clone into an empty folder, follow the README only; tests pass and result tables regenerate.

## 9. Lessons

- Update this file right after a mistake, in the step it belongs to.
- Commit it on its own as `docs(workflow): ...`.
- Sharpen an existing rule rather than add a second one.

So far (from planning):

- A search summary can misalign a results table. Read numbers from the paper PDF itself.
- Compare a metric with the "always guess the largest class" score before calling it good.
- Check licence and private details before reusing a file from another project.
- Check that a paper's metrics agree with each other before setting a target (UNet++ reports F1 below IoU, so its IoU is not plain foreground IoU).

## Skills

| Step | Skill |
|---|---|
| Reading and reviews (0, slice 04) | `research`, `paper-lookup`, `peer-review` |
| Plan (1) | `superpowers:writing-plans` |
| Implement (3) | `superpowers:test-driven-development`, `ecc:pytorch-patterns` |
| Failed training (4) | `superpowers:systematic-debugging` |
| Enhancement comparison (5) | `statistical-analysis` |
| Before any claim | `verifying-results-before-claiming` |
| Figures | `scientific-visualization` |
| References | `citation-management` |
| Deliverables | `docx`, `pdf`, `pptx` |
| Last writing pass (7) | `humanizer` |

A marketplace search on 2026-12-25 found nothing trusted enough to install: all relevant hits had 23 installs or fewer.

## Who does what

- **Main session:** plans, reviews, talks to the student, commits.
- **Sonnet subagents:** write code and files.
- Run agents in parallel only when they touch different files.

## Gates (Definition of Done)

| Gate | Command or evidence |
|---|---|
| Tests pass | `uv run pytest` |
| Lint and CI pass | `uv run ruff check .` and the green check on the pull request |
| Protocol sheet locked before training | `git log` shows its commit before the runs |
| Results are reproducible | each results JSON has seed, config, commit |
| Compared with the paper | published vs ours table |
| Looked at, not only measured | predictions viewed, noted in the slice doc |
| Reviewed | plan review and code/results review recorded |
| Writing | every number traced |
| Submission | clean-clone check passed |

## Deliverables

- [ ] Presentation on the implementation
- [ ] Documentation covering all four papers
- [ ] GitHub repository with the implementation
- [ ] Demo video (extra)
