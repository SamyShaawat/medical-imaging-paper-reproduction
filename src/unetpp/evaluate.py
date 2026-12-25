"""Test one trained run once: python -m unetpp.evaluate --run unet_s0

The only code that touches test images. Writes the predicted masks and the metrics to
results/unetpp/{run}_test.npz and .json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from runlog import check_can_run, save_result
from unetpp.data import DATA_ROOT, checked_ids, load_case, predict_image, split_ids
from unetpp.metrics import PooledMetrics
from unetpp.models import build_model

TEST_STRIDE = 16


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    results = Path("results/unetpp")
    result_path = results / f"{args.run}_test.json"
    check_can_run(result_path, args.allow_dirty)
    if not (results / f"{args.run}_val.json").exists():
        raise FileNotFoundError(f"no {args.run}_val.json in {results}: finish training first")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best = torch.load(Path("checkpoints") / args.run / "best.pt", map_location="cpu")
    trained = json.loads((results / f"{args.run}_val.json").read_text())
    if best["epoch"] != trained["metrics"]["best_epoch"]:
        raise ValueError(
            f"best.pt is from epoch {best['epoch']} but {args.run}_val.json records "
            f"{trained['metrics']['best_epoch']}: the checkpoint is not this run's"
        )
    config = best["config"]
    model = build_model(config["arch"]).to(device)
    model.load_state_dict(best["model"])

    pooled = PooledMetrics()  # all test pixels together
    masks, per_image_dice = {}, {}
    for case_id in split_ids(checked_ids(), config["split_seed"])[2]:
        image, target = load_case(DATA_ROOT / case_id)
        prob = predict_image(model, image, stride=TEST_STRIDE)
        pooled.update(prob, target)
        single = PooledMetrics()
        single.update(prob, target)
        per_image_dice[case_id] = single.compute()["dice"]
        masks[case_id] = prob > 0.5

    np.savez_compressed(results / f"{args.run}_test.npz", **masks)
    save_result(
        result_path,
        {**config, "run": args.run, "epoch": best["epoch"], "test_stride": TEST_STRIDE},
        {**pooled.compute(), "per_image_dice": per_image_dice},
        args.allow_dirty,
    )


if __name__ == "__main__":
    main()
