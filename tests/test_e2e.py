"""End-to-end tests: every step runs as its own process, the way a user runs it.

The processes use this checkout's src/ and run on the CPU. Each works in a temporary git
repo with synthetic data, so the real data/, results/ and mlflow.db are never touched.
"""

import json
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from unetpp.data import split_ids

ROOT = Path(__file__).resolve().parents[1]
ENV = {
    **os.environ,
    "PYTHONPATH": str(ROOT / "src"),
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "2",
    "MLFLOW_DISABLE_TELEMETRY": "true",
}
TIMEOUT = 300
EPOCH = ["--epochs", "1"]


def run(cwd, *command, env=ENV, stdin=None):
    """Run one process to the end; returns it with stdout and stderr joined."""
    return subprocess.run(
        command, check=False, cwd=cwd, env=env, input=stdin, text=True, timeout=TIMEOUT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )


def together(*jobs):
    """Run (cwd, *command) jobs at the same time, at most three at once."""
    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(lambda job: run(*job), jobs))


def ok(*done):
    for process in done:
        assert process.returncode == 0, f"{process.args}\n{process.stdout}"


def refused(process, message):
    assert process.returncode != 0 and message in process.stdout, (
        f"{process.args}\nexit {process.returncode}\n{process.stdout}"
    )


def python(*args):
    return [sys.executable, *args]


def git(cwd, *args):
    done = run(cwd, "git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args)
    ok(done)
    return done.stdout.strip()


def make_repo(path):
    """A git repo with one commit holding src/."""
    (path / "src").mkdir(parents=True)
    (path / "src" / "code.py").write_text("x = 1\n")
    git(path, "init")
    git(path, "add", "-A")
    git(path, "commit", "-m", "init")
    return path


def check_result(path, repo):
    """The fields every result file must have; returns its contents."""
    result = json.loads(path.read_text())
    assert set(result) >= {"config", "metrics", "commit", "dirty", "versions", "finished_at"}
    assert result["commit"] == git(repo, "rev-parse", "HEAD")
    assert result["dirty"] is False
    assert set(result["versions"]) >= {
        "python", "torch", "torchvision", "medmnist", "numpy", "scikit-learn"
    }
    return result


def snapshot(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


# MedMNIST


def make_medmnist(repo, dataset, shape, classes, n_train=70):
    make_repo(repo)
    rng = np.random.default_rng(0)
    arrays = {}
    for split, n in [("train", n_train), ("val", 21), ("test", 14)]:
        arrays[f"{split}_images"] = rng.integers(0, 256, (n, *shape), dtype=np.uint8)
        arrays[f"{split}_labels"] = (np.arange(n) % classes).astype(np.uint8)[:, None]
    (repo / "data").mkdir()
    np.savez(repo / "data" / f"{dataset}.npz", **arrays)
    return repo


def medmnist_train(dataset, tau, *extra):
    return python(
        "-m", "medmnist_repro.train",
        "--dataset", dataset, "--tau", tau, "--seed", "0", *extra,
    )


def medmnist_evaluate(run_name, select):
    return python("-m", "medmnist_repro.evaluate", "--run", run_name, "--select", select)


def check_medmnist_test(repo, run_name, select, classes):
    out = repo / "results" / "medmnist"
    result = check_result(out / f"{run_name}_{select}_test.json", repo)
    assert result["config"]["select"] == select
    metrics = result["metrics"]
    for key in ("auc", "acc", "bacc", "macro_f1"):
        assert 0 <= metrics[key] <= 1, key
    assert all(0 <= value <= 1 for value in metrics["per_class_recall"])
    assert np.shape(metrics["confusion"]) == (classes, classes)
    assert np.sum(metrics["confusion"]) == 14
    with np.load(out / f"{run_name}_{select}_test.npz") as saved:
        assert saved["y_true"].shape == (14,) and saved["y_score"].shape == (14, classes)


def test_medmnist_command_line(tmp_path):
    derma = make_medmnist(tmp_path / "derma", "dermamnist", (28, 28, 3), 7)
    breast = make_medmnist(tmp_path / "breast", "breastmnist", (28, 28), 2)
    name = "dermamnist_tau1_aug_s0_pilot"
    grey = "breastmnist_tau0_noaug_s0_pilot"
    train = medmnist_train("dermamnist", "1.0", "--augment", *EPOCH)

    ok(*together((derma, *train), (breast, *medmnist_train("breastmnist", "0", *EPOCH))))
    out = derma / "results" / "medmnist"
    val = check_result(out / f"{name}_val.json", derma)
    assert val["config"]["augment"] is True and val["config"]["tau"] == 1.0
    for select in ("auc", "bacc"):
        for key in ("auc", "acc", "bacc"):
            assert 0 <= val["metrics"][select][key] <= 1

    ok(*together(
        (derma, *medmnist_evaluate(name, "auc")),
        (derma, *medmnist_evaluate(name, "bacc")),
        (breast, *medmnist_evaluate(grey, "auc")),
    ))
    for select in ("auc", "bacc"):
        check_medmnist_test(derma, name, select, 7)
    check_medmnist_test(breast, grey, "auc", 2)

    # Nothing is ever overwritten.
    before = snapshot(out)
    assert len(before) == 5  # one val JSON, two test JSONs, two npz
    for done in together((derma, *train), (derma, *medmnist_evaluate(name, "auc"))):
        refused(done, "already exists")
    assert snapshot(out) == before

    (derma / "src" / "code.py").write_text("x = 2\n")
    refused(run(derma, *medmnist_train("dermamnist", "0", *EPOCH)), "uncommitted changes")
    assert snapshot(out) == before


def test_medmnist_killed_and_rerun(tmp_path):
    repo = make_medmnist(tmp_path, "dermamnist", (28, 28, 3), 7, n_train=256)
    name = "dermamnist_tau1_noaug_s0_pilot"
    command = medmnist_train("dermamnist", "1", "--epochs", "3")
    result = repo / "results" / "medmnist" / f"{name}_val.json"
    log = repo / "train.log"

    with log.open("w") as file:
        process = subprocess.Popen(
            [command[0], "-u", *command[1:]], cwd=repo, env=ENV,
            stdout=file, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + TIMEOUT
            while f"{name} epoch 1/3" not in log.read_text():
                assert process.poll() is None, log.read_text()
                assert time.monotonic() < deadline, log.read_text()
                time.sleep(0.02)
        finally:
            process.kill()  # SIGKILL: no chance to clean up
            process.wait(TIMEOUT)
    assert process.returncode == -9, log.read_text()
    assert not result.exists()

    done = run(repo, *command)
    ok(done)
    assert "epoch 1/3" not in done.stdout and "epoch 3/3" in done.stdout  # resumed
    history = check_result(result, repo)["metrics"]["history"]
    assert [row["epoch"] for row in history] == [0, 1, 2]
    assert list(result.parent.iterdir()) == [result]


# UNet++

ARCHS = ["unet", "unetpp", "unetpp_ds"]
IDS = [f"case{i}" for i in range(10)]
TEST_IDS = split_ids(IDS)[2]  # 3 of the 10
# Test images: (height, width) and channels. Smaller than a patch, RGBA, grey.
TEST_SHAPES = dict(zip(TEST_IDS, [((64, 80), 3), ((96, 128), 4), ((120, 100), 1)], strict=True))


def make_nuclei(repo):
    make_repo(repo)
    rng = np.random.default_rng(0)
    for case_id in IDS:
        (height, width), channels = TEST_SHAPES.get(case_id, ((96, 96), 3))
        mask = np.zeros((height, width), np.uint8)
        mask[20:50, 30:60] = 255
        image = rng.integers(0, 256, (height, width, channels), np.uint8).squeeze()
        case = repo / "data" / "nuclei" / "stage1_train" / case_id
        for folder, pixels in [("images", image), ("masks", mask)]:
            (case / folder).mkdir(parents=True)
            Image.fromarray(pixels).save(case / folder / f"{case_id}.png")
    return repo


def unetpp(module, *args):
    """The unetpp command with the expected image count lowered to the synthetic 10."""
    code = f"import unetpp.data; unetpp.data.N_IMAGES = 10; from unetpp.{module} import main; main()"
    return python("-c", code, *args)


def unetpp_train_args(arch):
    return [
        "--arch", arch, "--seed", "0", "--batch", "2",
        "--patches-per-epoch", "4", "--val-patches", "2", *EPOCH,
    ]


def test_unetpp_command_line(tmp_path):
    # One repo per arm: three processes must not create one mlflow.db at the same time.
    repos = {arch: make_nuclei(tmp_path / arch) for arch in ARCHS}

    refused(
        run(repos["unet"], *python("-m", "unetpp.train", *unetpp_train_args("unet"))),
        "expected 670 image folders in data/nuclei/stage1_train, found 10",
    )
    assert not (repos["unet"] / "results").exists()

    ok(*together(*(
        (repo, *unetpp("train", *unetpp_train_args(arch))) for arch, repo in repos.items()
    )))
    ok(*together(*(
        (repo, *unetpp("evaluate", "--run", f"{arch}_s0_pilot")) for arch, repo in repos.items()
    )))

    for arch, repo in repos.items():
        out = repo / "results" / "unetpp"
        val = check_result(out / f"{arch}_s0_pilot_val.json", repo)
        assert val["config"]["arch"] == arch and val["metrics"]["best_epoch"] == 1
        test = check_result(out / f"{arch}_s0_pilot_test.json", repo)
        for key in ("mean_iou", "dice", "fg_iou"):
            assert 0 <= test["metrics"][key] <= 1, key
        assert set(test["metrics"]["per_image_dice"]) == set(TEST_IDS)
        with np.load(out / f"{arch}_s0_pilot_test.npz") as masks:
            assert set(masks.files) == set(TEST_IDS)
            for case_id in TEST_IDS:
                assert masks[case_id].shape == TEST_SHAPES[case_id][0]
                assert masks[case_id].dtype == bool


# Training scripts

# Stands in for `uv run --no-sync python -m MODULE ARGS`: records it, writes the val JSON.
STUB = """
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
with open("calls.jsonl", "a") as log:
    log.write(json.dumps(args) + "\\n")
module = args[args.index("-m") + 1]
value = lambda flag: args[args.index(flag) + 1]
if module == "medmnist_repro.train":
    aug = "aug" if "--augment" in args else "noaug"
    name = f"{value('--dataset')}_tau{value('--tau')}_{aug}_s{value('--seed')}"
    folder = Path("results/medmnist")
else:
    name = f"{value('--arch')}_s{value('--seed')}"
    folder = Path("results/unetpp")
if name == os.environ.get("FAIL_RUN"):
    sys.exit(1)
folder.mkdir(parents=True, exist_ok=True)
(folder / f"{name}_val.json").write_text("{}")
"""

# Gives each recorded command to the real parser, and prints the result file it would write.
PARSE = """
import importlib, json, sys

class Parsed(Exception):
    pass

def stop(path, *args):
    raise Parsed(str(path))

for line in sys.stdin:
    args = json.loads(line)
    assert args[:4] == ["run", "--no-sync", "python", "-m"], args
    module = importlib.import_module(args[4])
    module.check_can_run = stop  # the first thing main() calls after parsing
    try:
        module.main(args[5:])
    except Parsed as parsed:
        print("PATH", parsed)
"""


@pytest.mark.parametrize(
    "script, package, count, failing",
    [
        ("run_medmnist.sh", "medmnist", 36, "dermamnist_tau0.5_aug_s2"),
        ("run_unetpp.sh", "unetpp", 9, "unetpp_s1"),
    ],
)
def test_training_script(tmp_path, script, package, count, failing):
    (tmp_path / "bin").mkdir()
    (tmp_path / "stub.py").write_text(STUB)
    uv = tmp_path / "bin" / "uv"
    python_stub = shlex.join([sys.executable, str(tmp_path / "stub.py")])
    uv.write_text(f'#!/bin/sh\nexec {python_stub} "$@"\n')
    uv.chmod(0o755)
    env = {**ENV, "PATH": f"{uv.parent}{os.pathsep}{os.environ['PATH']}"}
    bash = ["bash", str(ROOT / "scripts" / script)]
    calls = tmp_path / "calls.jsonl"
    results = tmp_path / "results" / package

    # One failed run: the queue goes on and the script says so.
    done = run(tmp_path, *bash, env={**env, "FAIL_RUN": failing})
    assert done.returncode != 0 and f"FAILED {failing}" in done.stdout, done.stdout
    recorded = calls.read_text().splitlines()
    assert len(recorded) == len(set(recorded)) == count
    assert len(list(results.glob("*_val.json"))) == count - 1
    assert not (results / f"{failing}_val.json").exists()

    # The rerun does only the failed one, and the run after that does nothing.
    for expected in (1, 0):
        calls.write_text("")
        ok(run(tmp_path, *bash, env=env))
        assert len(calls.read_text().splitlines()) == expected

    modules = {json.loads(line)[4] for line in recorded}
    assert all(module.endswith(".train") for module in modules), modules  # never evaluate
    parsed = run(tmp_path, *python("-c", PARSE), stdin="\n".join(recorded))
    ok(parsed)
    paths = [line[5:] for line in parsed.stdout.splitlines() if line.startswith("PATH ")]
    # The real code names each run as the script expects when it skips finished ones.
    assert len(paths) == count
    assert {Path(p).name for p in paths} == {p.name for p in results.glob("*_val.json")} | {
        f"{failing}_val.json"
    }


# Enhancement procedure

# Mean validation (accuracy, balanced accuracy); E0 is tau0_noaug.
VALIDATION = {
    "tau0_noaug": (0.74, 0.50),
    "tau0_aug": (0.90, 0.90),  # best of all, but tau = 0: not a candidate
    "tau0.5_noaug": (0.73, 0.55),
    "tau1_noaug": (0.72, 0.60),
    "tau0.5_aug": (0.72, 0.65),  # the best within 0.03 accuracy of E0
    "tau1_aug": (0.60, 0.80),  # higher, but loses too much accuracy
}
CHOSEN = "tau0.5_aug"


def test_enhancement_procedure(tmp_path):
    text = (ROOT / "docs" / "protocols" / "enhancement.md").read_text()
    snippets = re.findall(r"python - <<'PY'\n(.*?)^PY$", text, re.DOTALL | re.MULTILINE)
    assert len(snippets) == 2
    select, confirm = snippets

    out = tmp_path / "results" / "medmnist"
    out.mkdir(parents=True)
    y = np.repeat([0, 1], [90, 10])
    for config, (acc, bacc) in VALIDATION.items():
        for seed in range(5):
            shift = (seed - 2) / 100  # the seeds differ; their mean is the value above
            metrics = {"bacc": {"acc": acc + shift, "bacc": bacc + shift}}
            name = f"dermamnist_{config}_s{seed}"
            (out / f"{name}_val.json").write_text(json.dumps({"metrics": metrics}))
            if config == CHOSEN:  # finds the rare class, misses a few common images
                pred = y.copy()
                pred[: seed % 3] = 1
            else:  # always the common class (also what any other choice would load)
                pred = np.zeros_like(y)
            np.savez(out / f"{name}_bacc_test.npz", y_true=y, y_score=np.eye(2)[pred])

    ok(run(tmp_path, *python("-"), stdin=select))
    selection = out / "selection.json"
    assert json.loads(selection.read_text())["chosen"] == CHOSEN

    ok(run(tmp_path, *python("-"), stdin=confirm))
    result = json.loads((out / "enhancement.json").read_text())
    assert result["chosen"] == CHOSEN
    assert result["gain"] > 0 and result["lo"] > 0
    assert result["criterion_1"] is True and result["criterion_2"] is True

    before = selection.read_bytes()
    refused(run(tmp_path, *python("-"), stdin=select), "FileExistsError")
    assert selection.read_bytes() == before
