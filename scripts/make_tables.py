"""Turn the result files into the public tables and figures.

python scripts/make_tables.py

Reads only results/ and writes results/tables/*.md and results/figures/*.png.
Every number is a mean over seeds; sd is the sample standard deviation (ddof=1).
A missing result file stops the script and is named in the error.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Published ResNet-18 (28) values: docs/protocols/medmnist.md, "Targets and pass rule".
MEDMNIST_TARGETS = {
    "dermamnist": {"auc": 0.917, "acc": 0.735},
    "bloodmnist": {"auc": 0.998, "acc": 0.958},
    "breastmnist": {"auc": 0.901, "acc": 0.863},
}
MEDMNIST_TOLERANCE = 0.02
# Published values in percent as (mean, sd over 20 trials): docs/protocols/unetpp.md,
# "Targets and pass rule". The accepted range is mean - sd to mean + sd.
UNETPP_TARGETS = {
    "unet": {"mean_iou": (90.57, 1.26), "dice": (83.64, 2.97)},
    "unetpp": {"mean_iou": (92.44, 1.20)},
    "unetpp_ds": {"mean_iou": (92.37, 0.98), "dice": (90.14, 3.82)},
}
REPRODUCTION_SEEDS = range(3)  # both protocols: seeds 0, 1, 2

ARCH_NAMES = {"unet": "U-Net", "unetpp": "UNet++", "unetpp_ds": "UNet++ deep supervision"}
BASELINE = "tau0_noaug"
CONFIG_NAMES = {  # docs/protocols/enhancement.md, "Configurations"
    "tau0_noaug": "E0 baseline",
    "tau0.5_noaug": "E1, tau 0.5",
    "tau1_noaug": "E1, tau 1",
    "tau0_aug": "E2, augmentation",
    "tau0.5_aug": "E3, tau 0.5 and augmentation",
    "tau1_aug": "E3, tau 1 and augmentation",
}
CLASSES = [  # DermaMNIST label order
    "actinic keratoses",
    "basal cell carcinoma",
    "benign keratosis",
    "dermatofibroma",
    "melanoma",
    "melanocytic nevi",
    "vascular lesions",
]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # colour-blind-safe set
STYLE = {
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": False,
}


def read(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing result file: {path}")
    return json.loads(path.read_text())


def mean_sd(values) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1))


def inside(value: float, target: float, tolerance: float) -> bool:
    """Within target +- tolerance, edges included (1e-9 absorbs float error)."""
    return abs(value - target) <= tolerance + 1e-9


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


def medmnist_table(results: Path) -> str:
    rows, derma = [], []
    for dataset, targets in MEDMNIST_TARGETS.items():
        runs = [
            read(results / "medmnist" / f"{dataset}_{BASELINE}_s{s}_auc_test.json")["metrics"]
            for s in REPRODUCTION_SEEDS
        ]
        for metric, target in targets.items():
            mean, sd = mean_sd([run[metric] for run in runs])
            ok = inside(mean, target, MEDMNIST_TOLERANCE)
            if dataset == "dermamnist":
                derma.append(ok)
            rows.append(
                [
                    dataset.capitalize().replace("mnist", "MNIST"),
                    "AUC" if metric == "auc" else "accuracy",
                    f"{target:.3f}",
                    f"{mean:.4f} ± {sd:.4f}",
                    f"{target - MEDMNIST_TOLERANCE:.3f} to {min(target + MEDMNIST_TOLERANCE, 1):.3f}",
                    "pass" if ok else "miss",
                    "decides" if dataset == "dermamnist" else "reported only",
                ]
            )
    header = ["Dataset", "Measure", "Published", "Ours (mean ± sd)", "Target range", "Result",
              "Role"]
    return (
        table(header, rows)
        + f"\nVerdict (DermaMNIST, both measures): **{'pass' if all(derma) else 'miss'}**. "
        + "Seeds 0 to 2; sd is the sample standard deviation.\n"
    )


def unetpp_table(results: Path) -> str:
    rows, iou, passed = [], {}, False
    for arch, targets in UNETPP_TARGETS.items():
        runs = [
            read(results / "unetpp" / f"{arch}_s{s}_test.json")["metrics"]
            for s in REPRODUCTION_SEEDS
        ]
        for metric, (target, tolerance) in targets.items():
            mean, sd = mean_sd([100 * run[metric] for run in runs])
            ok = inside(mean, target, tolerance)
            decides = arch == "unetpp" and metric == "mean_iou"
            if metric == "mean_iou":
                iou[arch] = mean
            if decides:
                passed = ok
            rows.append(
                [
                    ARCH_NAMES[arch],
                    "mean IoU" if metric == "mean_iou" else "Dice/F1",
                    f"{target:.2f} ± {tolerance:.2f}",
                    f"{mean:.2f} ± {sd:.2f}",
                    f"{target - tolerance:.2f} to {target + tolerance:.2f}",
                    "pass" if ok else "miss",
                    "decides" if decides else "reported only",
                ]
            )
    header = ["Model", "Measure", "Published", "Ours (mean ± sd)", "Target range", "Result",
              "Role"]
    above = "above" if iou["unetpp"] > iou["unet"] else "not above"
    return (
        table(header, rows)
        + "\nVerdict (UNet++ without deep supervision, mean IoU): "
        + f"**{'pass' if passed else 'miss'}**. "
        + f"Its mean IoU is {above} that of our U-Net (directional only). "
        + "Values in percent, seeds 0 to 2; sd is the sample standard deviation.\n"
    )


def load_enhancement(results: Path) -> tuple[dict, dict]:
    """The bootstrap result and, for each configuration, one test metrics dict per seed."""
    folder = results / "medmnist"
    chosen = read(folder / "selection.json")["chosen"]
    boot = read(folder / "enhancement.json")
    if boot["chosen"] != chosen:
        raise ValueError(f"selection.json chose {chosen}, enhancement.json {boot['chosen']}")
    seeds = range(len(boot["per_seed"]))  # the seeds the confirmatory test used
    runs = {
        config: [
            read(folder / f"dermamnist_{config}_s{s}_bacc_test.json")["metrics"] for s in seeds
        ]
        for config in CONFIG_NAMES
    }
    return boot, runs


def enhancement_table(boot: dict, runs: dict) -> str:
    rows = []
    for config, name in CONFIG_NAMES.items():
        cells = [f"**{name} (chosen)**" if config == boot["chosen"] else name]
        for metric in ("bacc", "acc", "auc", "macro_f1"):
            mean, sd = mean_sd([run[metric] for run in runs[config]])
            cells.append(f"{mean:.4f} ± {sd:.4f}")
        rows.append(cells)
    header = ["Configuration", "Balanced accuracy", "Accuracy", "AUC", "Macro F1"]
    success = boot["criterion_1"] and boot["criterion_2"]
    return table(header, rows) + (
        f"\nChosen configuration against E0: balanced accuracy gain {boot['gain']:+.4f}, "
        f"95% bootstrap interval {boot['lo']:+.4f} to {boot['hi']:+.4f}; "
        f"accuracy change {boot['accuracy_change']:+.4f}.\n\n"
        f"Gain above 0 with an interval that excludes 0: "
        f"{'met' if boot['criterion_1'] else 'not met'}. "
        f"Accuracy drop at most 0.03: {'met' if boot['criterion_2'] else 'not met'}. "
        f"Enhancement: **{'success' if success else 'not successful'}**.\n\n"
        f"Test set, mean ± sample sd over {len(boot['per_seed'])} seeds.\n"
    )


def recall_figure(boot: dict, runs: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6.5), layout="constrained")
    y = np.arange(len(CLASSES))
    for offset, config, colour in ((-0.2, BASELINE, BLUE), (0.2, boot["chosen"], ORANGE)):
        recall = np.mean([run["per_class_recall"] for run in runs[config]], axis=0)
        bars = ax.barh(y + offset, recall, 0.37, color=colour, label=CONFIG_NAMES[config])
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=11)
    ax.set_yticks(y, CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("test recall (mean over seeds)")
    fig.legend(loc="outside upper center", ncols=2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_figure(boot: dict, runs: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.3), sharey=True, layout="constrained")
    for ax, config in zip(axes, (BASELINE, boot["chosen"]), strict=True):
        counts = np.sum([run["confusion"] for run in runs[config]], axis=0)
        share = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(share):
            colour = "white" if value > 0.55 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=colour, fontsize=10.5)
        ax.set_title(CONFIG_NAMES[config])
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
        ax.set_xlabel("predicted class")
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(CLASSES)), CLASSES)
    axes[0].set_ylabel("true class")
    fig.colorbar(image, ax=axes, shrink=0.6, label="share of the true class")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def curves_figure(results: Path, boot: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), layout="constrained")
    seeds = range(len(boot["per_seed"]))
    panels = [  # axis, folder, key, [(run prefix, label, colour, seeds)]
        (
            axes[0],
            "medmnist",
            "bacc",
            [
                (f"dermamnist_{config}", CONFIG_NAMES[config], colour, seeds)
                for config, colour in ((BASELINE, BLUE), (boot["chosen"], ORANGE))
            ],
        ),
        (
            axes[1],
            "unetpp",
            "val_loss",
            [
                (arch, ARCH_NAMES[arch], colour, REPRODUCTION_SEEDS)
                for arch, colour in zip(ARCH_NAMES, (BLUE, ORANGE, AQUA), strict=True)
            ],
        ),
    ]
    for ax, folder, key, lines in panels:
        for prefix, label, colour, run_seeds in lines:
            for seed in run_seeds:
                history = read(results / folder / f"{prefix}_s{seed}_val.json")["metrics"]
                history = history["history"]
                ax.plot(
                    [h["epoch"] for h in history],
                    [h[key] for h in history],
                    color=colour,
                    linewidth=1.3,
                    label=label if seed == 0 else None,
                )
        ax.set_xlabel("epoch")
        ax.grid(axis="y", color="#e5e5e5")
        ax.legend(fontsize=11)
    axes[0].set_title("DermaMNIST: validation balanced accuracy")
    axes[1].set_title("Nuclei: validation loss")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    results = parser.parse_args(argv).results

    boot, runs = load_enhancement(results)
    tables = {  # all built before any is written, so a missing file leaves no half set
        "medmnist": medmnist_table(results),
        "unetpp": unetpp_table(results),
        "enhancement": enhancement_table(boot, runs),
    }
    (results / "tables").mkdir(exist_ok=True)
    for name, text in tables.items():
        (results / "tables" / f"{name}.md").write_text(text)

    figures = results / "figures"
    figures.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        recall_figure(boot, runs, figures / "recall.png")
        confusion_figure(boot, runs, figures / "confusion.png")
        curves_figure(results, boot, figures / "curves.png")


if __name__ == "__main__":
    main()
