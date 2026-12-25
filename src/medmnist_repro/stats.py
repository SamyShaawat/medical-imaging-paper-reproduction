"""Choice of the enhanced configuration and its bootstrap confidence interval."""

import numpy as np


def select_config(val: dict, baseline: str, max_drop: float = 0.03) -> str:
    """Highest balanced accuracy among configs losing at most max_drop accuracy.

    If none qualifies, the highest balanced accuracy of all of them.
    """
    others = [name for name in val if name != baseline]
    floor = val[baseline]["acc"] - max_drop - 1e-9  # float tolerance
    allowed = [name for name in others if val[name]["acc"] >= floor]
    return max(allowed or others, key=lambda name: val[name]["bacc"])


def paired_bootstrap(y, pred_new, pred_base, n_boot=10000, seed=0) -> dict:
    """Balanced accuracy gain of new over base with a 95% percentile interval.

    y holds the labels [images]; the predictions are labels [seeds, images].
    """
    y = np.asarray(y)
    # +1 where only the new model is right, -1 where only the base is right.
    diff = (np.asarray(pred_new) == y).astype(float) - (np.asarray(pred_base) == y)
    n_seeds, n_images = diff.shape

    def per_seed_gain(image_counts):
        """Balanced accuracy difference per seed; image i is counted image_counts[i] times."""
        class_counts = np.bincount(y, weights=image_counts)
        present = (class_counts > 0).sum()
        # Each image's share of the mean recall over the classes present.
        weights = image_counts / np.maximum(class_counts[y], 1) / present
        return diff @ weights

    per_seed = per_seed_gain(np.ones(n_images))
    rng = np.random.default_rng(seed)
    gains = np.empty(n_boot)
    for i in range(n_boot):
        seed_counts = np.bincount(rng.integers(n_seeds, size=n_seeds), minlength=n_seeds)
        image_counts = np.bincount(rng.integers(n_images, size=n_images), minlength=n_images)
        gains[i] = seed_counts @ per_seed_gain(image_counts) / n_seeds
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return {
        "gain": float(per_seed.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "per_seed": per_seed.tolist(),
    }
