"""Train one arm and seed: python -m unetpp.train --arch unet --seed 0

Writes checkpoints/{run}/{last,best}.pt and results/unetpp/{run}_val.json.
Rerunning the same command continues an interrupted run. Test images are not touched.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from runlog import check_can_run, git, save_result, set_seed
from unetpp.data import DATA_ROOT, checked_ids, extract_patches, load_case, split_ids
from unetpp.metrics import bce_dice_loss
from unetpp.models import build_model

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"  # must be set before the import
import mlflow

LR = 3e-4
PATIENCE = 10
STRIDE = 32
SPLIT_SEED = 0


def check_finite(loss: torch.Tensor) -> None:
    if not torch.isfinite(loss).all():
        raise FloatingPointError(f"loss is {loss.item()}; training stopped")


def load_patches(ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """All patches of these images as uint8: images [N,3,96,96], masks [N,1,96,96]."""
    images, masks = [], []
    for case_id in ids:
        image, mask = load_case(DATA_ROOT / case_id)
        image = np.round(image * 255).astype(np.uint8)  # back to the PNG values, lossless
        images.append(extract_patches(image, stride=STRIDE))
        masks.append(extract_patches(mask, stride=STRIDE))
    images = torch.from_numpy(np.concatenate(images)).permute(0, 3, 1, 2)
    return images, torch.from_numpy(np.concatenate(masks)).unsqueeze(1)


def batch_loss(model, images, masks, device) -> torch.Tensor:
    x = images.to(device).float() / 255
    y = masks.to(device).float()
    outputs = model(x)
    loss = sum(bce_dice_loss(out, y) for out in outputs)  # deep supervision: sum
    check_finite(loss)
    return loss


def train_epoch(model, optimizer, images, masks, order, batch, device) -> float:
    """One pass over the patches listed in order; returns the mean loss per patch."""
    model.train()
    total = 0.0
    for chunk in order.split(batch):
        optimizer.zero_grad()
        loss = batch_loss(model, images[chunk], masks[chunk], device)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(chunk)
    return total / len(order)


@torch.inference_mode()
def validation_loss(model, images, masks, batch, device) -> float:
    model.eval()
    total = 0.0
    for x, y in zip(images.split(batch), masks.split(batch), strict=True):
        total += batch_loss(model, x, y, device).item() * len(x)
    return total / len(images)


def save_checkpoint(state: dict, path: Path) -> None:
    """Write to a temporary file first, so an interrupt cannot damage the old checkpoint."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=["unet", "unetpp", "unetpp_ds"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patches-per-epoch", type=int, default=3000)
    parser.add_argument("--val-patches", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run = f"{args.arch}_s{args.seed}"
    if args.limit_images:
        run += f"_limit{args.limit_images}"
    # A trial with other settings must never take an official run name.
    unnamed = ("epochs", "batch", "patches_per_epoch", "val_patches")
    if any(getattr(args, name) != parser.get_default(name) for name in unnamed):
        run += "_pilot"
    result_path = Path("results/unetpp") / f"{run}_val.json"
    check_can_run(result_path, args.allow_dirty)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "arch": args.arch,
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": LR,
        "batch": args.batch,
        "patches_per_epoch": args.patches_per_epoch,
        "val_patches": args.val_patches,
        "limit_images": args.limit_images,
        "patience": PATIENCE,
        "stride": STRIDE,
        "split_seed": SPLIT_SEED,
        "src_tree": git("rev-parse", "HEAD:src"),  # no resume after a code change
    }

    train_ids, val_ids, _ = split_ids(checked_ids(), SPLIT_SEED)
    images, masks = load_patches(train_ids[: args.limit_images])
    val_images, val_masks = load_patches(val_ids[: args.limit_images])
    if args.val_patches:
        # Own generator: the same validation patches for every arm, seed and epoch.
        generator = torch.Generator().manual_seed(0)
        keep = torch.randperm(len(val_images), generator=generator)[: args.val_patches]
        val_images, val_masks = val_images[keep], val_masks[keep]

    model = build_model(args.arch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    folder = Path("checkpoints") / run
    folder.mkdir(parents=True, exist_ok=True)
    epoch, best_epoch, best_loss, history, run_id = 0, 0, float("inf"), [], None
    if (folder / "last.pt").exists():
        state = torch.load(folder / "last.pt", map_location="cpu")
        if state["config"] != config:
            raise ValueError(
                f"{folder} holds a run with different settings; "
                "delete the folder or use the same settings"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        epoch, history, run_id = state["epoch"], state["history"], state["run_id"]
        best_epoch, best_loss = state["best_epoch"], state["best_loss"]
        print(f"{run}: resuming after epoch {epoch}")

    # ./mlflow.db as an absolute path: MLflow caches its database connection by this string.
    mlflow.set_tracking_uri(f"sqlite:///{Path.cwd() / 'mlflow.db'}")
    mlflow.set_experiment("unetpp")
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else run) as tracked:
        if run_id is None:
            run_id = tracked.info.run_id
            mlflow.log_params(config)
            mlflow.set_tag("commit", git("rev-parse", "HEAD"))

        while epoch < args.epochs and epoch - best_epoch < PATIENCE:
            start = time.perf_counter()
            order = torch.randperm(len(images))[: args.patches_per_epoch]
            train_loss = train_epoch(model, optimizer, images, masks, order, args.batch, device)
            val_loss = validation_loss(model, val_images, val_masks, args.batch, device)
            epoch += 1
            seconds = time.perf_counter() - start
            history.append(
                {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "seconds": seconds}
            )
            if val_loss < best_loss:
                best_epoch, best_loss = epoch, val_loss
                best = {"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss}
                save_checkpoint({**best, "config": config}, folder / "best.pt")
            last = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_loss": best_loss,
                "history": history,
                "rng": torch.get_rng_state(),
                "run_id": run_id,
                "config": config,
            }
            save_checkpoint(last, folder / "last.pt")
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)
            print(
                f"{run} epoch {epoch}: train {train_loss:.4f} val {val_loss:.4f} "
                f"best {best_epoch} ({seconds:.0f}s)"
            )

    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
    metrics = {
        "best_epoch": best_epoch,
        "val_loss": best_loss,
        "history": history,
        "train_patches": len(images),
        "val_patches": len(val_images),
        "peak_gpu_mib": peak,
    }
    save_result(result_path, config, metrics, args.allow_dirty)


if __name__ == "__main__":
    main()
