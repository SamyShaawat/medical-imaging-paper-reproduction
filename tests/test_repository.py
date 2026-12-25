"""Guards for a public repository: what may be tracked and where links point."""

import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10 * 1024 * 1024
PRIVATE_NAMES = {"WORKFLOW.md", "CLAUDE.md"}
PRIVATE_DIRS = {
    "data",
    "checkpoints",
    "papers",
    "mlruns",
    "mlartifacts",
    ".superpowers",
    ".claude",
}
PRIVATE_SUFFIXES = {".pdf", ".pt", ".pth", ".ckpt", ".log", ".mp4", ".pem", ".key"}
# Inline links and images, reference definitions, HTML images.
LINK = re.compile(
    r"\]\(\s*(<[^>]*>|[^)\s]+)"
    r"|^ {0,3}\[[^\]^]+\]:\s*(<[^>]*>|\S+)"
    r"""|<img\b[^>]*?\ssrc\s*=\s*["']([^"']*)["']""",
    re.MULTILINE | re.IGNORECASE,
)
CODE = re.compile(
    r"^[ \t]*(`{3,}|~{3,}).*?(^[ \t]*\1[`~]*[ \t]*$|\Z)|`[^`\n]*`",
    re.MULTILINE | re.DOTALL,
)


def is_forbidden(path):
    """Whether a repository path is private or generated and must not be tracked."""
    p = PurePosixPath(path)
    suffix = p.suffix.lower()
    if p.name in PRIVATE_NAMES or PRIVATE_DIRS & set(p.parts[:-1]):
        return True
    if p.name.startswith(("mlflow.db", ".env")) or suffix == ".env":
        return True
    if suffix == ".pdf" and path.startswith("docs/report/"):
        return False
    return suffix in PRIVATE_SUFFIXES


def tracked_files(root=ROOT):
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    return [name for name in out.decode().split("\0") if name]


def markdown_text(path):
    """The Markdown of a .md file, or of the Markdown cells of a notebook."""
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".ipynb":
        return text
    cells = json.loads(text)["cells"]
    return "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")


def runs_scored_before_selection(root):
    """Enhanced DermaMNIST test results made before the choice was committed."""
    early = []
    for name in tracked_files(root):
        # Named {dataset}_tau{t}_{aug}_s{seed}[_pilot]_{select}_test.json
        found = re.fullmatch(
            r"results/medmnist/dermamnist_(.+)_s\d+_(?:auc|bacc)_test\.json", name
        )
        if not found or found[1] == "tau0_noaug":  # pilot names do not match
            continue
        commit = json.loads((root / name).read_text())["commit"]
        chosen = f"{commit}:results/medmnist/selection.json"
        if subprocess.run(
            ["git", "cat-file", "-e", chosen], cwd=root, check=False
        ).returncode:
            early.append(name)
    return early


@pytest.mark.parametrize(
    ("path", "forbidden"),
    [
        ("WORKFLOW.md", True),
        ("docs/WORKFLOW.md", True),
        ("src/CLAUDE.md", True),
        ("data/x.npz", True),
        ("mlflow.db-journal", True),
        (".env", True),
        ("checkpoints/best", True),
        ("paper.pdf", True),
        ("model.PT", True),
        ("docs/report/report.pdf", False),
        ("results/medmnist/x_test.npz", False),
        ("README.md", False),
    ],
)
def test_forbidden_path_rule(path, forbidden):
    assert is_forbidden(path) is forbidden


def test_no_private_or_generated_file_is_tracked():
    assert [f for f in tracked_files() if is_forbidden(f)] == []


def test_no_tracked_file_is_too_large():
    big = [f for f in tracked_files() if (ROOT / f).lstat().st_size > MAX_BYTES]
    assert big == []


def test_relative_markdown_links_exist():
    broken = []
    for name in tracked_files():
        if not name.lower().endswith((".md", ".ipynb")):
            continue
        text = CODE.sub("", markdown_text(ROOT / name))
        for groups in LINK.findall(text):
            target = "".join(groups).strip("<>")
            if re.match(r"https?:|mailto:|#", target):
                continue
            path = unquote(target.split("#")[0])
            # A leading slash means the repository root on GitHub.
            base = ROOT if path.startswith("/") else (ROOT / name).parent
            if not (base / path.lstrip("/")).exists():
                broken.append(f"{name}: {target}")
    assert not broken, "broken links:\n" + "\n".join(broken)


def test_enhanced_runs_are_tested_after_selection():
    # docs/protocols/enhancement.md: the choice is committed first.
    assert runs_scored_before_selection(ROOT) == []


@pytest.mark.parametrize("selection_first", [True, False])
def test_selection_order_guard(tmp_path, monkeypatch, selection_first):
    # Ignore the user's git configuration: identity, signing, hooks.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        command = ["git", *identity, *args]
        return subprocess.check_output(command, cwd=tmp_path, text=True).strip()

    out = tmp_path / "results" / "medmnist"
    out.mkdir(parents=True)

    def commit_selection():
        (out / "selection.json").write_text("{}")
        git("add", "-A")
        git("commit", "-m", "selection")

    git("init")
    git("commit", "--allow-empty", "-m", "init")
    assert runs_scored_before_selection(tmp_path) == []  # no results yet
    if selection_first:
        commit_selection()
    head = json.dumps({"commit": git("rev-parse", "HEAD")})
    enhanced = "dermamnist_tau0.5_aug_s0_bacc_test.json"
    for run in (
        enhanced,
        "dermamnist_tau0_noaug_s0_bacc_test.json",
        "dermamnist_tau1_noaug_s0_pilot_bacc_test.json",
    ):
        (out / run).write_text(head)
    git("add", "-A")
    git("commit", "-m", "results")
    if not selection_first:
        commit_selection()
    expected = [] if selection_first else [f"results/medmnist/{enhanced}"]
    assert runs_scored_before_selection(tmp_path) == expected
