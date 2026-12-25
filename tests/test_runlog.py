import json
import random
import subprocess

import numpy as np
import pytest
import torch

from runlog import save_result, set_seed


def git(*args):
    subprocess.run(["git", *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A temporary git repo with one commit, used as the working directory."""
    monkeypatch.chdir(tmp_path)
    git("init")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "code.py").write_text("x = 1\n")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-m", "init")
    return tmp_path


def test_writes_seed_commit_versions(repo):
    path = repo / "results" / "run.json"
    save_result(path, {"seed": 0}, {"acc": 0.5})
    data = json.loads(path.read_text())
    assert set(data) == {"config", "metrics", "commit", "dirty", "versions", "finished_at"}
    assert data["config"]["seed"] == 0
    assert data["metrics"] == {"acc": 0.5}
    assert len(data["commit"]) == 40
    assert data["dirty"] is False
    assert set(data["versions"]) == {
        "python", "torch", "torchvision", "medmnist", "numpy", "scikit-learn"
    }


def test_refuses_overwrite(repo):
    path = repo / "results" / "run.json"
    save_result(path, {"seed": 0}, {"acc": 0.5})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_result(path, {"seed": 1}, {"acc": 0.9})
    assert path.read_bytes() == before


def test_refuses_dirty_tree(repo):
    # Changes in results/ and docs/ happen while training runs: not dirty.
    for folder in ("results", "docs"):
        (repo / folder).mkdir()
        (repo / folder / "notes.txt").write_text("new\n")
    save_result(repo / "results" / "clean.json", {"seed": 0}, {})

    (repo / "src" / "new.py").write_text("y = 2\n")  # untracked file counts
    path = repo / "results" / "run.json"
    with pytest.raises(RuntimeError):
        save_result(path, {"seed": 0}, {})
    assert not path.exists()
    save_result(path, {"seed": 0}, {}, allow_dirty=True)
    assert json.loads(path.read_text())["dirty"] is True


def test_requires_seed(repo):
    path = repo / "results" / "run.json"
    with pytest.raises(KeyError):
        save_result(path, {}, {})
    assert not path.exists()


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_refuses_non_finite_metric(repo, value):
    path = repo / "results" / "run.json"
    with pytest.raises(ValueError):
        save_result(path, {"seed": 0}, {"acc": value})
    assert not path.exists()


def test_set_seed_repeats_random_numbers():
    def draw(seed):
        set_seed(seed)
        return random.random(), np.random.rand(), torch.rand(1).item()

    first = draw(0)
    assert draw(0) == first
    assert all(a != b for a, b in zip(first, draw(1), strict=True))
