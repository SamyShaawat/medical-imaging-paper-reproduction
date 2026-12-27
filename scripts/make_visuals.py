"""Images and GIFs for the README, written to docs/assets/.

python scripts/make_visuals.py samples
python scripts/make_visuals.py learning --recording DIR
python scripts/make_visuals.py predictions

The learning GIF needs a copy of checkpoints/unetpp_s0/last.pt saved after every epoch;
training itself keeps only the latest one.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from unetpp import data
from unetpp.models import build_model

CLASSES = [  # DermaMNIST label order
    "actinic\nkeratoses",
    "basal cell\ncarcinoma",
    "benign\nkeratosis",
    "dermato-\nfibroma",
    "melanoma",
    "melanocytic\nnevi",
    "vascular\nlesions",
]
OUTLINE = "#f2a600"
PANEL = 320  # pixels, one panel of the learning GIF


def nuclei_split(part: int) -> list[str]:
    """Image ids of the fixed split: 0 train, 1 validation, 2 test."""
    return data.split_ids(data.checked_ids())[part]


def by_brightness(ids: list[str], quantiles) -> list[str]:
    """The ids at these positions when sorted from the darkest image to the brightest."""
    brightness = [data.load_case(data.DATA_ROOT / i)[0].mean() for i in ids]
    order = np.argsort(brightness)
    return [ids[order[int(q * (len(ids) - 1))]] for q in quantiles]


def square_crop(a: np.ndarray) -> np.ndarray:
    height, width = a.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return a[top : top + side, left : left + side]


def samples(args) -> None:
    with np.load(args.data / "dermamnist.npz") as file:
        images, labels = file["train_images"], file["train_labels"][:, 0]

    # Four train images of rising brightness, which covers the main image types.
    picks = by_brightness(nuclei_split(0), (0.55, 0.75, 0.88, 0.97))

    fig = plt.figure(figsize=(10.6, 5.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.65])
    top.suptitle("DermaMNIST: one training image per class (28 x 28 pixels)", fontsize=15)
    for label, ax in enumerate(top.subplots(1, len(CLASSES))):
        ax.imshow(images[labels == label][0], interpolation="nearest")
        ax.set_title(CLASSES[label], fontsize=12)
        ax.axis("off")
    bottom.suptitle("Nuclei: training images with the true mask outlined", fontsize=15)
    for case_id, ax in zip(picks, bottom.subplots(1, len(picks)), strict=True):
        image, mask = data.load_case(data.DATA_ROOT / case_id)
        ax.imshow(square_crop(image))
        ax.contour(
            square_crop(mask),
            levels=[0.5],
            colors=OUTLINE,
            linewidths=1.3,
            path_effects=[effects.withStroke(linewidth=2.6, foreground="black")],
        )
        ax.axis("off")
    fig.savefig(args.out / "samples.png", dpi=150)
    plt.close(fig)


def learning_frame(image, truth, pred, epoch: int) -> Image.Image:
    """Image, true mask and predicted mask side by side, with the epoch number."""
    gap, header = 16, 76
    font_file = font_manager.findfont("DejaVu Sans")
    big, small = ImageFont.truetype(font_file, 28), ImageFont.truetype(font_file, 22)
    width = 3 * PANEL + 2 * gap
    frame = Image.new("RGB", (width, header + PANEL), "white")
    draw = ImageDraw.Draw(frame)
    draw.text((width / 2, 4), f"Epoch {epoch}", "black", big, anchor="ma")
    panels = [
        ("validation image", Image.fromarray(np.round(image * 255).astype(np.uint8))),
        ("true mask", Image.fromarray(truth.astype(np.uint8) * 255)),
        ("predicted mask", Image.fromarray(pred.astype(np.uint8) * 255)),
    ]
    for i, (name, panel) in enumerate(panels):
        x = i * (PANEL + gap)
        draw.text((x + PANEL / 2, header - 8), name, "black", small, anchor="ms")
        frame.paste(panel.convert("RGB").resize((PANEL, PANEL), Image.Resampling.NEAREST),
                    (x, header))
    return frame


def learning(args) -> None:
    checkpoints = {}  # epoch -> state; a repeated epoch keeps the last file read
    for path in sorted(args.recording.glob("*.pt")):
        state = torch.load(path, map_location="cpu")
        checkpoints[state["epoch"]] = state["model"]
    if not checkpoints:
        raise FileNotFoundError(f"no .pt checkpoints in {args.recording}")

    # By default a fairly bright validation image, so the nuclei are easy to see.
    case_id = args.image or by_brightness(nuclei_split(1), [0.75])[0]
    image, truth = data.load_case(data.DATA_ROOT / case_id)
    model = build_model("unetpp")
    frames = []
    for epoch in sorted(checkpoints):
        model.load_state_dict(checkpoints[epoch])
        pred = data.predict_image(model, image) > 0.5
        frames.append(learning_frame(*map(square_crop, (image, truth, pred)), epoch))
    durations = [400] * (len(frames) - 1) + [3000]
    frames[0].save(
        args.out / "learning.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def predictions(args) -> None:
    folder = args.results / "unetpp"
    runs = {"U-Net": "unet_s0", "UNet++": "unetpp_s0"}
    needed = [folder / f"{run}_test.{ext}" for run in runs.values() for ext in ("json", "npz")]
    for path in needed:
        if not path.exists():
            raise FileNotFoundError(f"missing result file: {path}")
    dice = {
        name: json.loads((folder / f"{run}_test.json").read_text())["metrics"]["per_image_dice"]
        for name, run in runs.items()
    }
    masks = {name: np.load(folder / f"{run}_test.npz") for name, run in runs.items()}
    ranked = sorted(dice["UNet++"], key=dice["UNet++"].get, reverse=True)
    rows = {"best": ranked[0], "median": ranked[len(ranked) // 2], "worst": ranked[-1]}

    fig, axes = plt.subplots(3, 4, figsize=(10.6, 8.6), layout="constrained")
    for row, (rank, case_id) in zip(axes, rows.items(), strict=True):
        image, truth = data.load_case(data.DATA_ROOT / case_id)
        row[0].imshow(square_crop(image))
        row[1].imshow(square_crop(truth), cmap="gray", vmin=0, vmax=1)
        for ax, name in zip(row[2:], runs, strict=True):
            ax.imshow(square_crop(masks[name][case_id]), cmap="gray", vmin=0, vmax=1)
            ax.text(
                0.04, 0.96, f"Dice {dice[name][case_id]:.3f}", transform=ax.transAxes,
                va="top", fontsize=13, color="black",
                bbox={"facecolor": "white", "edgecolor": "black"},
            )
        row[0].set_ylabel(f"{rank} image", fontsize=15)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axes[0], ["test image", "true mask", *runs], strict=True):
        ax.set_title(title, fontsize=15)
    fig.savefig(args.out / "predictions.png", dpi=150, facecolor="white")
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["samples", "learning", "predictions"])
    parser.add_argument("--recording", type=Path, help="folder of checkpoints (learning)")
    parser.add_argument("--image", help="validation image id (learning); default: a bright one")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("docs/assets"))
    args = parser.parse_args(argv)
    if args.command == "learning" and args.recording is None:
        parser.error("learning needs --recording DIR")
    data.DATA_ROOT = args.data / "nuclei" / "stage1_train"
    args.out.mkdir(parents=True, exist_ok=True)
    {"samples": samples, "learning": learning, "predictions": predictions}[args.command](args)


if __name__ == "__main__":
    main()
