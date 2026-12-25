import json
import subprocess

import numpy as np
import pytest
import torch
from mlflow.tracking import MlflowClient
from PIL import Image

from unetpp import data, evaluate, train
from unetpp.data import load_case, predict_image, split_ids
from unetpp.metrics import PooledMetrics, bce_dice_loss
from unetpp.models import UNet, UNetPP

VARIANTS = [
    (UNet, {}, 1),
    (UNetPP, {}, 1),
    (UNetPP, {"deep_supervision": True}, 4),
]


def write_case(root, name, image, masks):
    """One case in the Data Science Bowl layout."""
    (root / name / "images").mkdir(parents=True)
    (root / name / "masks").mkdir()
    Image.fromarray(image).save(root / name / "images" / f"{name}.png")
    for i, mask in enumerate(masks):
        Image.fromarray(mask).save(root / name / "masks" / f"{i}.png")


def make_repo(folder):
    """A git repo with one commit and 10 small synthetic cases."""

    def git(*args):
        subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True)

    (folder / "src").mkdir(parents=True)
    (folder / "src" / "code.py").write_text("x = 1\n")
    git("init")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-m", "init")

    rng = np.random.default_rng(0)
    for i in range(10):
        height, width = (96, 128) if i % 2 else (128, 96)
        mask = np.zeros((height, width), np.uint8)
        mask[20:60, 30:70] = 255
        image = rng.integers(0, 80, (height, width, 4 if i % 3 == 0 else 3), np.uint8)
        image[mask > 0] += 150
        write_case(folder / "data" / "nuclei" / "stage1_train", f"case{i}", image, [mask])
    return folder


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(data, "N_IMAGES", 10)
    monkeypatch.chdir(make_repo(tmp_path / "a b"))
    return tmp_path


# Data and metrics


def test_split_disjoint_and_sized():
    ids = [f"id{i:03d}" for i in range(670)]
    parts = split_ids(ids)
    assert [len(p) for p in parts] == [335, 134, 201]
    assert sorted(parts[0] + parts[1] + parts[2]) == ids
    assert split_ids(ids[::-1]) == parts


def test_loads_rgba_and_grey(tmp_path):
    first = np.zeros((4, 5), np.uint8)
    second = np.zeros((4, 5), np.uint8)
    first[0, 0] = 255
    second[1, 1] = 255
    rgba = np.full((4, 5, 4), 51, np.uint8)
    rgba[..., 3] = 7  # alpha must be dropped, not blended
    for name, pixels in [("rgba", rgba), ("grey", np.full((4, 5), 51, np.uint8))]:
        write_case(tmp_path, name, pixels, [first, second])
        image, mask = load_case(tmp_path / name)
        assert image.shape == (4, 5, 3) and image.dtype == np.float32
        np.testing.assert_allclose(image, 0.2)
        assert mask.dtype == np.uint8
        np.testing.assert_array_equal(mask, (first | second) // 255)


class ZeroModel(torch.nn.Module):
    def forward(self, x):
        return [torch.zeros_like(x[:, :1])]


class FirstChannel(torch.nn.Module):
    """Returns the logit of channel 0, so the probability is channel 0 itself."""

    def forward(self, x):
        return [torch.logit(x[:, :1])]


@pytest.mark.parametrize("size", [(256, 256), (360, 360), (80, 130), (520, 696)])
def test_predict_keeps_size(size):
    prob = predict_image(ZeroModel(), np.zeros((*size, 3), np.float32))
    assert prob.shape == size
    np.testing.assert_allclose(prob, 0.5)


def test_stitching_is_identity():
    image = np.random.default_rng(0).uniform(0.01, 0.99, (130, 175, 3)).astype(np.float32)
    np.testing.assert_allclose(predict_image(FirstChannel(), image), image[..., 0], atol=1e-4)


def pooled(prob, target):
    metrics = PooledMetrics()
    metrics.update(np.array(prob, np.float32), np.array(target, np.uint8))
    return metrics.compute()


def test_metrics_by_hand():
    result = pooled([1, 0, 0, 0], [1, 1, 0, 0])
    assert result["fg_iou"] == pytest.approx(0.5)
    assert result["dice"] == pytest.approx(2 / 3)
    assert result["mean_iou"] == pytest.approx((0.5 + 2 / 3) / 2)


def test_metric_thresholds():
    assert pooled([0.72, 0], [1, 0])["mean_iou"] == pytest.approx(0.625)


def test_loss_perfect_is_near_zero():
    target = torch.tensor([1.0, 1.0, 0.0, 0.0])
    assert bce_dice_loss((target * 2 - 1) * 20, target) < 0.01


# Models


def test_param_counts():
    counts = [sum(p.numel() for p in cls(**kwargs).parameters()) for cls, kwargs, _ in VARIANTS]
    print("parameters U-Net, UNet++, UNet++ deep supervision:", counts)
    assert counts[0] == pytest.approx(7.8e6, rel=0.05)
    assert counts[1] == pytest.approx(9.0e6, rel=0.05)
    assert counts[2] == pytest.approx(9.0e6, rel=0.05)


@pytest.mark.parametrize("cls, kwargs, outputs", VARIANTS)
def test_output_shapes(cls, kwargs, outputs):
    with torch.no_grad():
        result = cls(**kwargs)(torch.zeros(2, 3, 96, 96))
    assert [tuple(out.shape) for out in result] == [(2, 1, 96, 96)] * outputs


@pytest.mark.parametrize("cls, kwargs, outputs", VARIANTS)
def test_every_parameter_gets_gradient(cls, kwargs, outputs):
    torch.manual_seed(0)
    model = cls(**kwargs)
    sum(out.mean() for out in model(torch.rand(2, 3, 32, 32))).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("cls, kwargs, outputs", VARIANTS)
def test_initialisation(cls, kwargs, outputs):
    torch.manual_seed(0)
    model = cls(**kwargs)
    for name, p in model.named_parameters():
        if name.endswith("bias"):
            assert p.abs().max() == 0, name
    seen = []
    model.down[-1].register_forward_hook(lambda module, inputs, out: seen.append(out.std()))
    with torch.no_grad():
        model(torch.rand(2, 3, 96, 96))
    assert seen[0] > 0.1  # the signal reaches the bottleneck


# Training and evaluation

ARGS = ["--arch", "unet", "--seed", "0", "--batch", "2", "--limit-images", "4",
        "--patches-per-epoch", "4", "--val-patches", "2"]
RUN = "unet_s0_limit4_pilot"


def test_check_finite_raises():
    train.check_finite(torch.tensor(1.0))
    with pytest.raises(FloatingPointError):
        train.check_finite(torch.tensor(float("nan")))


def read_history(folder):
    result = json.loads((folder / "results" / "unetpp" / f"{RUN}_val.json").read_text())
    return result["metrics"]["history"]


def test_resume(repo, monkeypatch):
    args = [*ARGS, "--epochs", "2"]
    real_epoch = train.train_epoch
    calls = []

    def interrupted(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real_epoch(*a, **k)

    monkeypatch.setattr(train, "train_epoch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        train.main(args)
    assert not (repo / "a b" / "results" / "unetpp" / f"{RUN}_val.json").exists()

    monkeypatch.setattr(train, "train_epoch", real_epoch)
    train.main(args)
    resumed = read_history(repo / "a b")
    assert [row["epoch"] for row in resumed] == [1, 2]
    assert len(list((repo / "a b" / "results").rglob("*_val.json"))) == 1
    client = MlflowClient(f"sqlite:///{repo / 'a b' / 'mlflow.db'}")
    experiment = client.get_experiment_by_name("unetpp")
    (run,) = client.search_runs([experiment.experiment_id])
    losses = client.get_metric_history(run.info.run_id, "train_loss")
    assert sorted(m.step for m in losses) == [1, 2]

    monkeypatch.chdir(make_repo(repo / "b"))
    train.main(args)
    whole = read_history(repo / "b")
    for key in ("train_loss", "val_loss"):
        assert [r[key] for r in resumed] == pytest.approx([r[key] for r in whole])


def test_resume_refuses_other_settings(repo):
    train.main([*ARGS, "--epochs", "1"])
    (repo / "a b" / "results" / "unetpp" / f"{RUN}_val.json").unlink()
    with pytest.raises(ValueError, match="different settings"):
        train.main([*ARGS, "--epochs", "2"])


def test_eval_uses_only_test_ids(repo, monkeypatch):
    train.main([*ARGS, "--epochs", "1"])
    loaded = []

    def spy(case_dir):
        loaded.append(case_dir.name)
        return load_case(case_dir)

    monkeypatch.setattr(evaluate, "load_case", spy)
    evaluate.main(["--run", RUN])

    test_ids = split_ids([f"case{i}" for i in range(10)])[2]
    out = repo / "a b" / "results" / "unetpp"
    result = json.loads((out / f"{RUN}_test.json").read_text())
    assert loaded == test_ids
    assert set(result["metrics"]["per_image_dice"]) == set(test_ids)
    assert set(result["metrics"]) == {"mean_iou", "dice", "fg_iou", "per_image_dice"}
    with np.load(out / f"{RUN}_test.npz") as masks:
        assert set(masks.files) == set(test_ids)
        assert masks[test_ids[0]].dtype == bool
    with pytest.raises(FileExistsError):
        evaluate.main(["--run", RUN])


def test_refuses_wrong_image_count(repo, monkeypatch):
    monkeypatch.setattr(data, "N_IMAGES", 11)
    with pytest.raises(ValueError, match="found 10"):
        train.main([*ARGS, "--epochs", "1"])


def test_evaluate_refuses_other_epoch(repo):
    train.main([*ARGS, "--epochs", "1"])
    path = repo / "a b" / "results" / "unetpp" / f"{RUN}_val.json"
    result = json.loads(path.read_text())
    result["metrics"]["best_epoch"] += 1
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="not this run's"):
        evaluate.main(["--run", RUN])
