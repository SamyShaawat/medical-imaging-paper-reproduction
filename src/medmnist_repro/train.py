"""Train ResNet-18 on a MedMNIST set; validate every epoch; resume if interrupted."""

import argparse
import os
from pathlib import Path

import torch
from medmnist import INFO

from medmnist_repro.evaluate import load_split, predict, score
from medmnist_repro.loss import class_log_prior, logit_adjusted_ce
from medmnist_repro.model import ResNet18
from runlog import check_can_run, git, save_result, set_seed

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"  # must be set before the import
import mlflow

LR = 0.001
BATCH = 128
MILESTONES = (50, 75)  # the learning rate is divided by 10 at these epochs


def augment_batch(images):
    """Random flips and a random rotation by k * 90 degrees, drawn per image."""
    images = images.clone()
    n = len(images)
    # CPU generator only, so one saved RNG state is enough to resume.
    for dim in (3, 2):  # horizontal, then vertical flip
        chosen = torch.rand(n) < 0.5
        images[chosen] = images[chosen].flip(dim)
    turns = torch.randint(0, 4, (n,))
    for k in (1, 2, 3):
        images[turns == k] = images[turns == k].rot90(k, (2, 3))
    return images


def train_epoch(model, optimizer, images, labels, log_prior, tau, augment):
    """One pass over the training set; returns mean loss and training accuracy."""
    model.train()
    total_loss, correct = 0.0, 0
    for batch in torch.randperm(len(images)).split(BATCH):
        x, y = images[batch], labels[batch]
        if augment:
            x = augment_batch(x)
        logits = model(x)
        loss = logit_adjusted_ce(logits, y, log_prior, tau)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()  # unadjusted logits
    return total_loss / len(images), correct / len(images)


def save_checkpoint(state: dict, path: Path):
    """Write to a temporary file first, so an interruption cannot break the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train ResNet-18 on a MedMNIST dataset.")
    parser.add_argument(
        "--dataset", choices=["dermamnist", "bloodmnist", "breastmnist"], required=True
    )
    parser.add_argument("--tau", type=float, choices=[0, 0.5, 1.0], required=True)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--limit", type=int, help="use only the first N training images")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    run = f"{args.dataset}_tau{args.tau:g}_{'aug' if args.augment else 'noaug'}_s{args.seed}"
    if args.limit is not None:
        run += f"_limit{args.limit}"
    # A trial with other settings must never take an official run name.
    if args.epochs != parser.get_default("epochs"):
        run += "_pilot"
    result_path = Path("results/medmnist") / f"{run}_val.json"
    check_can_run(result_path, args.allow_dirty)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    info = INFO[args.dataset]
    n_classes = len(info["label"])
    images, labels = load_split(args.dataset, "train", device)
    images, labels = images[: args.limit], labels[: args.limit]
    val_images, val_labels = load_split(args.dataset, "val", device)
    val_true = val_labels.cpu().numpy()
    log_prior = class_log_prior(labels, n_classes)
    model = ResNet18(info["n_channels"], n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    config = {
        "dataset": args.dataset,
        "tau": args.tau,
        "augment": args.augment,
        "seed": args.seed,
        "epochs": args.epochs,
        "limit": args.limit,
        "lr": LR,
        "batch": BATCH,
        "milestones": list(MILESTONES),
        "src_tree": git("rev-parse", "HEAD:src"),  # no resume after a code change
    }

    folder = Path("checkpoints") / run
    last = folder / "last.pt"
    done, best, history, run_id = 0, {}, [], None
    if last.exists():  # resume
        state = torch.load(last, map_location="cpu")
        if state["config"] != config:
            raise ValueError(
                f"{folder} was trained with other settings: "
                "delete the folder or use the same settings"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        done, best = state["epoch"], state["best"]
        history, run_id = state["history"], state["mlflow_run_id"]

    mlflow.set_tracking_uri(f"sqlite:///{Path.cwd()}/mlflow.db")
    mlflow.set_experiment("medmnist")
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else run) as active:
        if run_id is None:
            mlflow.log_params(config)
            mlflow.set_tag("commit", git("rev-parse", "HEAD"))

        for epoch in range(done, args.epochs):
            lr = LR * 0.1 ** sum(epoch >= m for m in MILESTONES)
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss, train_acc = train_epoch(
                model, optimizer, images, labels, log_prior, args.tau, args.augment
            )
            val = score(val_true, predict(model, val_images), info["task"])

            for select in ("auc", "bacc"):
                if select not in best or val[select] > best[select][select]:
                    best[select] = {"epoch": epoch, **val}
                    save_checkpoint(
                        {"model": model.state_dict(), "epoch": epoch, "val": val,
                         "config": config},
                        folder / f"{select}.pt",
                    )
            history.append(
                {"epoch": epoch, "lr": lr, "train_loss": loss, "train_acc": train_acc, **val}
            )
            save_checkpoint(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,  # number of finished epochs
                    "best": best,
                    "history": history,
                    "config": config,
                    "rng": torch.get_rng_state(),
                    "mlflow_run_id": active.info.run_id,
                },
                last,
            )
            metrics = {"train_loss": loss, "train_acc": train_acc}
            metrics.update({f"val_{name}": value for name, value in val.items()})
            mlflow.log_metrics(metrics, step=epoch)
            print(
                f"{run} epoch {epoch + 1}/{args.epochs} loss {loss:.4f} "
                f"train_acc {train_acc:.3f} val_auc {val['auc']:.3f} "
                f"val_bacc {val['bacc']:.3f}"
            )

        for select, entry in best.items():
            mlflow.log_metrics(
                {f"best_{select}_{name}": entry[name] for name in ("auc", "acc", "bacc")}
            )
        save_result(result_path, config, {**best, "history": history}, args.allow_dirty)


if __name__ == "__main__":
    main()
