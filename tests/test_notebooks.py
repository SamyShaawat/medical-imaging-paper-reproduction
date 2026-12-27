"""The demo notebooks, run from top to bottom against made-up data and results."""

import json
from pathlib import Path

import nbformat
import numpy as np
import pytest
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError
from test_reports import fake_nuclei, fake_results

from unetpp.data import split_ids

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def fake_tree(root, monkeypatch):
    """data/ and results/ as the notebooks expect them."""
    results = root / "results"
    fake_results(results)

    rng = np.random.default_rng(0)
    arrays = {}
    for split, n in [("train", 70), ("val", 21), ("test", 35)]:
        arrays[f"{split}_images"] = rng.integers(0, 256, (n, 28, 28, 3), dtype=np.uint8)
        arrays[f"{split}_labels"] = (np.arange(n) % 7).astype(np.uint8)[:, None]
    (root / "data").mkdir()
    np.savez(root / "data" / "dermamnist.npz", **arrays)

    # Predictions of the baseline: wrong on the first 5 test images.
    y_true = arrays["test_labels"][:, 0].astype(int)
    y_pred = y_true.copy()
    y_pred[:5] = (y_true[:5] + 1) % 7
    np.savez(results / "medmnist" / "dermamnist_tau0_noaug_s0_auc_test.npz",
             y_true=y_true, y_score=0.3 / 7 + 0.7 * np.eye(7)[y_pred])

    fake_nuclei(root / "data", monkeypatch)
    test_ids = split_ids([f"id{i}" for i in range(10)])[2]  # 3 of the 10
    mask = np.zeros((96, 96), bool)
    mask[20:50, 30:60] = True
    # Per image, UNet++ beats U-Net on two test images and loses on one.
    dice = {"unet": [0.5, 0.6, 0.9], "unetpp": [0.7, 0.8, 0.85], "unetpp_ds": [0.7, 0.8, 0.85]}
    for arch, values in dice.items():
        for seed in range(3):
            path = results / "unetpp" / f"{arch}_s{seed}_test.json"
            saved = json.loads(path.read_text())
            saved["metrics"]["per_image_dice"] = dict(zip(test_ids, values, strict=True))
            path.write_text(json.dumps(saved))
        np.savez(results / "unetpp" / f"{arch}_s0_test.npz", **dict.fromkeys(test_ids, mask))


@pytest.fixture
def tree(tmp_path, monkeypatch):
    fake_tree(tmp_path, monkeypatch)
    # The notebook kernel is a new process: it gets these from the environment.
    monkeypatch.setenv("REPRO_ROOT", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.delenv("MPLBACKEND", raising=False)
    return tmp_path


def execute(name):
    """Run one notebook from its own folder and return all the text it printed or showed."""
    notebook = nbformat.read(NOTEBOOKS / f"{name}.ipynb", as_version=4)
    NotebookClient(notebook, timeout=300, resources={"metadata": {"path": NOTEBOOKS}}).execute()
    outputs = [o for cell in notebook.cells if cell.cell_type == "code" for o in cell.outputs]
    assert any("image/png" in o.get("data", {}) for o in outputs), "no figure was shown"
    return "".join(o.get("text", "") + o.get("data", {}).get("text/markdown", "") for o in outputs)


def test_medmnist_notebook(tree):
    text = execute("medmnist")
    assert "0.9170 ± 0.0100" in text  # DermaMNIST AUC, seeds 0.907, 0.917, 0.927
    assert "Wrong on 5 of 35 test images." in text


def test_unetpp_notebook(tree):
    text = execute("unetpp")
    assert "7.76M" in text and "9.04M" in text
    assert "UNet++ higher on 2 of 3 images, U-Net higher on 1, equal on 0." in text


def test_missing_data_names_the_file_and_the_command(tree):
    (tree / "data" / "dermamnist.npz").unlink()
    with pytest.raises(CellExecutionError, match=r"(?s)dermamnist\.npz.*Create it with: curl"):
        execute("medmnist")


@pytest.mark.parametrize("name", ["medmnist", "unetpp"])
def test_committed_notebook_has_no_errors_or_local_paths(name):
    notebook = nbformat.read(NOTEBOOKS / f"{name}.ipynb", as_version=4)
    nbformat.validate(notebook)
    assert notebook.metadata.kernelspec.name == "python3"
    outputs = [o for cell in notebook.cells if cell.cell_type == "code" for o in cell.outputs]
    assert not [o for o in outputs if o.output_type == "error"]
    saved = json.dumps(outputs)
    assert "/home/" not in saved and "/media/" not in saved
