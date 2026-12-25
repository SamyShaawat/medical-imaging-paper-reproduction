#!/usr/bin/env bash
# All U-Net / UNet++ training runs. Run from the repository root; safe to restart:
# a run whose _val.json exists is skipped, an interrupted run resumes.
# A failed run is reported, the queue goes on, and the script exits non-zero.
#
# No test evaluation here, on purpose: each finished run is tested once, as a
# separate, deliberate step (docs/protocols/unetpp.md).
set -euo pipefail
trap 'exit 130' INT # Ctrl-C stops the queue, not only the current run
failed=0

for seed in 0 1 2; do
    for arch in unet unetpp unetpp_ds; do
        [[ -e results/unetpp/${arch}_s${seed}_val.json ]] && continue
        uv run --no-sync python -m unetpp.train --arch "$arch" --seed "$seed" ||
            { echo "FAILED ${arch}_s${seed}" >&2; failed=1; }
    done
done

exit "$failed"
