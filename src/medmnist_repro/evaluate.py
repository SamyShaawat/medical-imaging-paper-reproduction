"""Data loading, prediction, metrics, and the single test-set evaluation of a run."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from medmnist import INFO
from medmnist.evaluator import getACC, getAUC
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

from medmnist_repro.model import ResNet18
from runlog import check_can_run, save_result


def load_split(dataset: str, split: str, device):
    """Images [N,C,28,28] scaled to [-1, 1] and labels [N], both on the device."""
    with np.load(f"data/{dataset}.npz") as data:
        images = torch.from_numpy(data[f"{split}_images"]).to(device)
        labels = torch.from_numpy(data[f"{split}_labels"][:, 0]).long().to(device)
    if images.ndim == 3:  # grey images [N,28,28]
        images = images.unsqueeze(1)
    else:  # colour images [N,28,28,3]
        images = images.permute(0, 3, 1, 2)
    return (images.float() / 255 - 0.5) / 0.5, labels


@torch.no_grad()
def predict(model, images) -> np.ndarray:
    """Softmax probabilities [N, classes]."""
    model.eval()
    return torch.cat([model(batch).softmax(1) for batch in images.split(512)]).cpu().numpy()


def score(y_true, y_score, task: str) -> dict:
    """AUC and accuracy as MedMNIST defines them, and balanced accuracy."""
    return {
        "auc": float(getAUC(y_true, y_score, task)),
        "acc": float(getACC(y_true, y_score, task)),
        "bacc": float(balanced_accuracy_score(y_true, y_score.argmax(1))),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a finished run on the test set.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--select", choices=["auc", "bacc"], required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    out = Path("results/medmnist")
    path = out / f"{args.run}_{args.select}_test.json"
    check_can_run(path, args.allow_dirty)
    if not (out / f"{args.run}_val.json").exists():
        raise FileNotFoundError(f"training not finished: no {out / f'{args.run}_val.json'}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(f"checkpoints/{args.run}/{args.select}.pt", map_location="cpu")
    trained = json.loads((out / f"{args.run}_val.json").read_text())
    best_epoch = trained["metrics"][args.select]["epoch"]
    if checkpoint["epoch"] != best_epoch:
        raise ValueError(
            f"{args.select}.pt is from epoch {checkpoint['epoch']} but {args.run}_val.json "
            f"records {best_epoch}: the checkpoint is not this run's"
        )
    config = checkpoint["config"]
    info = INFO[config["dataset"]]
    labels = list(range(len(info["label"])))
    model = ResNet18(info["n_channels"], len(labels)).to(device)
    model.load_state_dict(checkpoint["model"])

    images, targets = load_split(config["dataset"], "test", device)
    y_true = targets.cpu().numpy()
    y_score = predict(model, images)
    y_pred = y_score.argmax(1)
    metrics = score(y_true, y_score, info["task"])
    metrics["macro_f1"] = float(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    metrics["per_class_recall"] = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    ).tolist()
    metrics["confusion"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    np.savez(path.with_suffix(".npz"), y_true=y_true, y_score=y_score)
    config = {**config, "run": args.run, "select": args.select, "epoch": checkpoint["epoch"]}
    save_result(path, config, metrics, args.allow_dirty)
    print(f"{args.run} [{args.select}] test auc {metrics['auc']:.3f} acc {metrics['acc']:.3f}")


if __name__ == "__main__":
    main()
