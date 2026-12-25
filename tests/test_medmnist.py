import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from mlflow import MlflowClient

from medmnist_repro import evaluate, train
from medmnist_repro.loss import logit_adjusted_ce
from medmnist_repro.model import ResNet18
from medmnist_repro.stats import paired_bootstrap, select_config

RUN = "dermamnist_tau1_aug_s0_limit64_pilot"
ARGS = [
    "--dataset", "dermamnist", "--tau", "1.0", "--augment",
    "--seed", "0", "--limit", "64", "--epochs", "2",
]


def git(*args):
    subprocess.run(["git", *args], check=True, capture_output=True)


def make_repo(path, monkeypatch):
    """A temporary git repo with committed src/ and a small fake DermaMNIST, as cwd."""
    (path / "src").mkdir(parents=True)
    (path / "src" / "code.py").write_text("x = 1\n")
    monkeypatch.chdir(path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    git("init")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-m", "init")
    rng = np.random.default_rng(0)
    arrays = {}
    for split, n in [("train", 70), ("val", 21), ("test", 14)]:
        arrays[f"{split}_images"] = rng.integers(0, 256, (n, 28, 28, 3), dtype=np.uint8)
        arrays[f"{split}_labels"] = (np.arange(n) % 7).astype(np.uint8)[:, None]
    (path / "data").mkdir()
    np.savez(path / "data" / "dermamnist.npz", **arrays)


def load_last():
    return torch.load(f"checkpoints/{RUN}/last.pt")


def train_interrupted(monkeypatch):
    """Run train.main(ARGS) and stop it at the start of the second epoch."""
    real_epoch, calls = train.train_epoch, []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real_epoch(*args)

    with monkeypatch.context() as patch:
        patch.setattr(train, "train_epoch", interrupted)
        with pytest.raises(KeyboardInterrupt):
            train.main(ARGS)


def test_resnet_shapes():
    assert ResNet18(3, 7)(torch.zeros(2, 3, 28, 28)).shape == (2, 7)


def test_tau_zero_is_plain_ce():
    logits, targets = torch.randn(5, 3), torch.tensor([0, 1, 0, 1, 1])
    log_prior = torch.tensor([0.4, 0.6, 0.0]).log()  # class 2 is absent: log 0 = -inf
    loss = logit_adjusted_ce(logits, targets, log_prior, 0.0)
    assert abs(loss - F.cross_entropy(logits, targets)) < 1e-6


def test_adjustment_favours_rare_class():
    logits, log_prior = torch.zeros(1, 2), torch.tensor([0.9, 0.1]).log()
    rare = logit_adjusted_ce(logits, torch.tensor([1]), log_prior, 1.0)
    common = logit_adjusted_ce(logits, torch.tensor([0]), log_prior, 1.0)
    assert rare.item() == pytest.approx(-math.log(0.1))
    assert common.item() == pytest.approx(-math.log(0.9))


def test_select_config_respects_drop():
    val = {
        "base": {"bacc": 0.50, "acc": 0.74},
        "A": {"bacc": 0.60, "acc": 0.70},
        "B": {"bacc": 0.55, "acc": 0.72},
    }
    assert select_config(val, "base") == "B"
    val["B"]["acc"] = 0.60
    assert select_config(val, "base") == "A"


def test_bootstrap_identical_is_zero():
    y = np.arange(30) % 3
    pred = np.stack([y, (y + 1) % 3])
    result = paired_bootstrap(y, pred, pred, n_boot=200)
    assert result == {"gain": 0.0, "lo": 0.0, "hi": 0.0, "per_seed": [0.0, 0.0]}


def test_bootstrap_detects_clear_gain():
    y = np.arange(60) % 3
    result = paired_bootstrap(y, np.stack([y, y]), np.zeros((2, 60), int), n_boot=200)
    assert result["lo"] > 0
    assert result["gain"] == pytest.approx(2 / 3)


def test_resume(tmp_path, monkeypatch):
    make_repo(tmp_path / "full", monkeypatch)
    train.main(ARGS)
    full_history = load_last()["history"]

    make_repo(tmp_path / "cut", monkeypatch)
    train_interrupted(monkeypatch)
    assert not list(Path("results").glob("**/*_val.json"))
    train.main(ARGS)

    state = load_last()
    assert state["epoch"] == 2
    assert len(list(Path("results").glob("**/*_val.json"))) == 1
    client = MlflowClient(f"sqlite:///{Path.cwd()}/mlflow.db")
    experiment = client.get_experiment_by_name("medmnist")
    [run] = client.search_runs([experiment.experiment_id])
    losses = client.get_metric_history(run.info.run_id, "train_loss")
    assert sorted(m.step for m in losses) == [0, 1]
    assert len(state["history"]) == len(full_history) == 2
    for resumed, full in zip(state["history"], full_history, strict=True):
        assert resumed == pytest.approx(full)


def test_resume_refuses_other_settings(tmp_path, monkeypatch):
    make_repo(tmp_path, monkeypatch)
    train_interrupted(monkeypatch)
    with pytest.raises(ValueError, match="other settings"):
        train.main([*ARGS[:-1], "3"])

    Path("src/code.py").write_text("x = 2\n")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-am", "change")
    with pytest.raises(ValueError, match="other settings"):
        train.main(ARGS)


def test_evaluate_once(tmp_path, monkeypatch):
    make_repo(tmp_path, monkeypatch)
    train.main([*ARGS[:-1], "1"])
    args = ["--run", RUN, "--select", "bacc"]
    evaluate.main(args)

    out = Path("results/medmnist")
    result = json.loads((out / f"{RUN}_bacc_test.json").read_text())
    assert result["config"]["select"] == "bacc"
    assert result["config"]["epoch"] == 0
    assert set(result["metrics"]) == {
        "auc", "acc", "bacc", "macro_f1", "per_class_recall", "confusion"
    }
    assert np.sum(result["metrics"]["confusion"]) == 14
    saved = np.load(out / f"{RUN}_bacc_test.npz")
    assert saved["y_true"].tolist() == (np.arange(14) % 7).tolist()
    assert saved["y_score"].shape == (14, 7)

    with pytest.raises(FileExistsError):
        evaluate.main(args)
    with pytest.raises(FileNotFoundError):
        evaluate.main(["--run", "missing", "--select", "auc"])


def test_evaluate_refuses_other_epoch(tmp_path, monkeypatch):
    make_repo(tmp_path, monkeypatch)
    train.main([*ARGS[:-1], "1"])
    path = Path("results/medmnist") / f"{RUN}_val.json"
    result = json.loads(path.read_text())
    result["metrics"]["auc"]["epoch"] += 1
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="not this run's"):
        evaluate.main(["--run", RUN, "--select", "auc"])
