"""List the finished training runs and their validation scores; run from the repo root."""

import json
from pathlib import Path


def medmnist(metrics):
    m = metrics["auc"]  # the best AUC checkpoint; its epoch is 0-based
    scores = f"auc {m['auc']:.3f}  acc {m['acc']:.3f}  bacc {m['bacc']:.3f}"
    return f"epoch {m['epoch'] + 1:>3}  {scores}"


def unetpp(metrics):
    return f"best epoch {metrics['best_epoch']:>3}  val_loss {metrics['val_loss']:.4f}"


# The totals are the number of runs queued by scripts/run_<folder>.sh.
for title, folder, total, describe in (
    ("MedMNIST", "medmnist", 36, medmnist),
    ("UNet++", "unetpp", 9, unetpp),
):
    paths = sorted(Path("results", folder).glob("*_val.json"))
    paths = [p for p in paths if not p.name.endswith("_pilot_val.json")]
    print(f"{title}: {len(paths)} of {total} runs finished")
    for path in paths:
        run = path.name.removesuffix("_val.json")
        print(f"  {run:<28}{describe(json.loads(path.read_text())['metrics'])}")
