import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "show_runs.py"


def show(cwd):
    done = subprocess.run(
        [sys.executable, SCRIPT], cwd=cwd, check=True, capture_output=True, text=True
    )
    return done.stdout.splitlines()


def write(path, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metrics": metrics}))


def test_no_results(tmp_path):
    assert show(tmp_path) == [
        "MedMNIST: 0 of 36 runs finished",
        "UNet++: 0 of 9 runs finished",
    ]


def test_lists_finished_runs_without_pilots(tmp_path):
    auc = {"epoch": 41, "auc": 0.9123, "acc": 0.75, "bacc": 0.5}
    medmnist = tmp_path / "results" / "medmnist"
    write(medmnist / "dermamnist_tau0_noaug_s0_val.json", {"auc": auc})
    write(medmnist / "dermamnist_tau0_noaug_s0_pilot_val.json", {"auc": auc})
    write(
        tmp_path / "results" / "unetpp" / "unet_s0_val.json",
        {"best_epoch": 17, "val_loss": 0.23456},
    )
    assert [" ".join(line.split()) for line in show(tmp_path)] == [
        "MedMNIST: 1 of 36 runs finished",
        "dermamnist_tau0_noaug_s0 epoch 42 auc 0.912 acc 0.750 bacc 0.500",
        "UNet++: 1 of 9 runs finished",
        "unet_s0 best epoch 17 val_loss 0.2346",
    ]
