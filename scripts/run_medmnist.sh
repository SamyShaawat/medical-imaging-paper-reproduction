#!/usr/bin/env bash
# All MedMNIST training runs. Run from the repository root; safe to restart:
# a run whose _val.json exists is skipped, an interrupted run resumes.
# A failed run is reported, the queue goes on, and the script exits non-zero.
#
# No test evaluation here, on purpose: the test set is used once per locked
# configuration, and the enhanced configuration must be chosen on validation and
# committed before any enhanced configuration is tested (docs/protocols/).
set -euo pipefail
trap 'exit 130' INT # Ctrl-C stops the queue, not only the current run
failed=0

train() { # dataset tau noaug|aug seed
    local run="${1}_tau${2}_${3}_s${4}" flags=()
    [[ $3 == aug ]] && flags=(--augment)
    [[ -e results/medmnist/${run}_val.json ]] && return 0
    uv run --no-sync python -m medmnist_repro.train \
        --dataset "$1" --tau "$2" --seed "$4" "${flags[@]}" ||
        { echo "FAILED $run" >&2; failed=1; }
}

# Baselines first.
for dataset in dermamnist breastmnist bloodmnist; do
    for seed in 0 1 2; do
        train "$dataset" 0 noaug "$seed"
    done
done

# Rest of the DermaMNIST grid, by seed, so every configuration gets seed 0 first.
for seed in 0 1 2 3 4; do
    for tau in 0 0.5 1; do
        for aug in noaug aug; do
            train dermamnist "$tau" "$aug" "$seed"
        done
    done
done

exit "$failed"
