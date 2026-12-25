"""Data Science Bowl 2018 nuclei: load, split, pad, cut into patches, stitch back."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Relative to the working directory: one folder per image id.
DATA_ROOT = Path("data/nuclei/stage1_train")
N_IMAGES = 670


def all_ids() -> list[str]:
    return [p.name for p in DATA_ROOT.iterdir() if p.is_dir()]


def checked_ids() -> list[str]:
    """All image ids; stop if the download is incomplete or has extra folders."""
    ids = all_ids()
    if len(ids) != N_IMAGES:
        raise ValueError(f"expected {N_IMAGES} image folders in {DATA_ROOT}, found {len(ids)}")
    return ids


def load_case(case_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the image [H,W,3] in 0-1 and the union of its nucleus masks [H,W]."""
    # convert("RGB") drops the alpha channel and repeats a grey channel three times.
    with Image.open(case_dir / "images" / f"{case_dir.name}.png") as file:
        image = np.asarray(file.convert("RGB"), dtype=np.float32) / 255
    mask = np.zeros(image.shape[:2], np.uint8)
    for path in sorted((case_dir / "masks").glob("*.png")):
        with Image.open(path) as file:
            mask |= np.asarray(file.convert("L")) > 0
    return image, mask


def split_ids(ids: list[str], seed: int = 0) -> tuple[list, list, list]:
    """Random image-level split: 50% train, 20% validation, the rest test (335/134/201)."""
    ids = sorted(ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    shuffled = [ids[i] for i in order]
    a = len(ids) * 5 // 10
    b = a + len(ids) * 2 // 10
    return shuffled[:a], shuffled[a:b], shuffled[b:]


def pad_to_grid(a: np.ndarray, patch: int = 96, stride: int = 32) -> np.ndarray:
    """Reflect-pad bottom and right until patches at this stride cover the image exactly."""
    pads = []
    for size in a.shape[:2]:
        target = patch if size <= patch else patch + -(-(size - patch) // stride) * stride
        pads.append((0, target - size))
    pads += [(0, 0)] * (a.ndim - 2)  # no padding of the channel axis
    return np.pad(a, pads, mode="reflect")


def _corners(a: np.ndarray, patch: int, stride: int) -> list[tuple[int, int]]:
    """Top-left corner of every patch, row by row."""
    height, width = a.shape[:2]
    return [
        (y, x)
        for y in range(0, height - patch + 1, stride)
        for x in range(0, width - patch + 1, stride)
    ]


def extract_patches(a: np.ndarray, patch: int = 96, stride: int = 32) -> np.ndarray:
    """Cut [H,W] or [H,W,3] into [N,patch,patch] or [N,patch,patch,3]."""
    a = pad_to_grid(a, patch, stride)
    return np.stack([a[y : y + patch, x : x + patch] for y, x in _corners(a, patch, stride)])


@torch.inference_mode()
def predict_image(model, image: np.ndarray, stride: int = 16, batch: int = 64) -> np.ndarray:
    """Nucleus probability [H,W] of a whole image, averaged over overlapping patches."""
    patch = 96
    model.eval()
    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    height, width = image.shape[:2]
    padded = pad_to_grid(image, patch, stride)
    corners = _corners(padded, patch, stride)
    patches = torch.from_numpy(extract_patches(padded, patch, stride)).permute(0, 3, 1, 2)

    total = torch.zeros(padded.shape[:2], device=device)
    count = torch.zeros_like(total)
    for start in range(0, len(corners), batch):
        outputs = model(patches[start : start + batch].to(device))
        # With deep supervision there are several outputs: average their probabilities.
        probs = torch.stack([out.sigmoid() for out in outputs]).mean(0)
        for prob, (y, x) in zip(probs[:, 0], corners[start : start + batch], strict=True):
            total[y : y + patch, x : x + patch] += prob
            count[y : y + patch, x : x + patch] += 1
    return (total / count)[:height, :width].cpu().numpy()
