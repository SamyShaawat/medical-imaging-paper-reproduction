"""The report scripts on made-up result files and tiny fake checkpoints."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from unetpp import data
from unetpp.models import build_model


def load_script(name):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tables = load_script("make_tables")
visuals = load_script("make_visuals")


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def fake_results(root):
    """A full set of result files. Seed s adds 0.01 * s to every score."""
    rng = np.random.default_rng(0)
    for dataset, target in tables.MEDMNIST_TARGETS.items():
        for s in range(3):
            metrics = {k: v - 0.01 + 0.01 * s for k, v in target.items()}
            write(root / "medmnist" / f"{dataset}_tau0_noaug_s{s}_auc_test.json",
                  {"metrics": metrics})
    for i, config in enumerate(tables.CONFIG_NAMES):
        for s in range(5):
            run = f"dermamnist_{config}_s{s}"
            confusion = rng.integers(1, 30, (7, 7)) + 60 * np.eye(7, dtype=int)
            metrics = {k: 0.5 + 0.02 * i + 0.01 * s for k in ("bacc", "acc", "auc", "macro_f1")}
            metrics["confusion"] = confusion.tolist()
            metrics["per_class_recall"] = (confusion.diagonal() / confusion.sum(1)).tolist()
            write(root / "medmnist" / f"{run}_bacc_test.json", {"metrics": metrics})
            history = [
                {"epoch": e, "bacc": 0.7 - 0.5 * np.exp(-e / 15) + rng.normal(0, 0.01)}
                for e in range(100)
            ]
            write(root / "medmnist" / f"{run}_val.json", {"metrics": {"history": history}})
    write(root / "medmnist" / "selection.json", {"chosen": "tau1_aug"})
    write(
        root / "medmnist" / "enhancement.json",
        {"chosen": "tau1_aug", "gain": 0.1, "lo": 0.05, "hi": 0.15, "per_seed": [0.1] * 5,
         "accuracy_change": -0.02, "criterion_1": True, "criterion_2": True},
    )
    for arch, targets in tables.UNETPP_TARGETS.items():
        for s in range(3):
            iou = (targets["mean_iou"][0] - 1 + s) / 100
            write(root / "unetpp" / f"{arch}_s{s}_test.json",
                  {"metrics": {"mean_iou": iou, "dice": 0.85 + 0.01 * s}})
            history = [
                {"epoch": e, "val_loss": 0.2 + np.exp(-e / 8) + rng.normal(0, 0.01)}
                for e in range(1, 30 + 5 * s)
            ]
            write(root / "unetpp" / f"{arch}_s{s}_val.json", {"metrics": {"history": history}})


@pytest.mark.parametrize(
    ("value", "expected"),
    [(92.44, True), (91.24, True), (93.64, True), (91.23, False), (93.65, False)],
)
def test_inside_unetpp_range(value, expected):
    assert tables.inside(value, *tables.UNETPP_TARGETS["unetpp"]["mean_iou"]) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.715, True), (0.735, True), (0.755, True), (0.7149, False), (0.7551, False)],
)
def test_inside_medmnist_range(value, expected):
    assert tables.inside(value, 0.735, tables.MEDMNIST_TOLERANCE) is expected


def test_table_numbers_and_figures(tmp_path):
    fake_results(tmp_path)
    tables.main(["--results", str(tmp_path)])

    # DermaMNIST AUC seeds 0.907, 0.917, 0.927: mean 0.917, sample sd (ddof=1) 0.01.
    medmnist = (tmp_path / "tables" / "medmnist.md").read_text()
    assert "| 0.9170 ± 0.0100 | 0.897 to 0.937 | pass | decides |" in medmnist
    assert "| 0.978 to 1.000 |" in medmnist  # BloodMNIST AUC 0.998: the range stops at 1
    # UNet++ seeds 91.44, 92.44, 93.44 percent: mean 92.44, sample sd 1.00.
    unetpp = (tmp_path / "tables" / "unetpp.md").read_text()
    assert "| 92.44 ± 1.20 | 92.44 ± 1.00 | 91.24 to 93.64 | pass | decides |" in unetpp
    # E0 seeds 0.50 to 0.54: mean 0.52, sample sd sqrt(0.001 / 4) = 0.0158.
    enhancement = (tmp_path / "tables" / "enhancement.md").read_text()
    assert "| E0 baseline | 0.5200 ± 0.0158 |" in enhancement
    assert "**E3, tau 1 and augmentation (chosen)**" in enhancement
    assert "+0.0500 to +0.1500" in enhancement
    for name in ("recall", "confusion", "curves"):
        with Image.open(tmp_path / "figures" / f"{name}.png") as figure:
            assert figure.width <= 1600


def test_missing_file_is_named(tmp_path):
    fake_results(tmp_path)
    (tmp_path / "unetpp" / "unet_s2_test.json").unlink()
    with pytest.raises(FileNotFoundError, match="unet_s2_test.json"):
        tables.main(["--results", str(tmp_path)])
    assert not (tmp_path / "tables").exists()


def fake_nuclei(root, monkeypatch, n=10):
    monkeypatch.setattr(data, "N_IMAGES", n)
    monkeypatch.setattr(data, "DATA_ROOT", data.DATA_ROOT)  # restored after the test
    rng = np.random.default_rng(0)
    for i in range(n):
        case = root / "nuclei" / "stage1_train" / f"id{i}"
        (case / "images").mkdir(parents=True)
        (case / "masks").mkdir()
        image = rng.integers(0, 90, (96, 96, 3), dtype=np.uint8)
        mask = np.zeros((96, 96), np.uint8)
        mask[20:50, 30:60] = 255
        image[mask > 0] += 120
        Image.fromarray(image).save(case / "images" / f"id{i}.png")
        Image.fromarray(mask).save(case / "masks" / "m.png")


def test_learning_gif_has_one_frame_per_epoch(tmp_path, monkeypatch):
    fake_nuclei(tmp_path / "data", monkeypatch)
    torch.manual_seed(0)
    recording = tmp_path / "recording"
    recording.mkdir()
    model = build_model("unetpp").state_dict()
    for name, epoch in [("a", 3), ("b", 1), ("c", 2), ("d", 2)]:  # epoch 2 twice
        torch.save({"model": model, "epoch": epoch}, recording / f"{name}.pt")
    visuals.main(["learning", "--recording", str(recording), "--data", str(tmp_path / "data"),
                  "--out", str(tmp_path / "out")])
    with Image.open(tmp_path / "out" / "learning.gif") as gif:
        assert gif.n_frames == 3
        assert gif.width <= 1000
        gif.seek(2)
        assert gif.info["duration"] == 3000
