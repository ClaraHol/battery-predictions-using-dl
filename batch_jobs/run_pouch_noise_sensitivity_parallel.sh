#!/bin/bash
#BSUB -J pouch_oracle_noise
#BSUB -o outputs/pouch_oracle_noise_%J.out
#BSUB -e outputs/pouch_oracle_noise_%J.err
#BSUB -n 12
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 01:00
#BSUB -R "rusage[mem=3GB]"
#BSUB -M 3GB

set -euo pipefail

# Submit this job from the repository root, matching the working LOCO launcher:
#   /zhome/e3/5/167986/Desktop/battery-predictions-using-dl
REPO_ROOT="${LS_SUBCWD:-$PWD}"

if [ ! -f "$REPO_ROOT/.venv_reproduction/bin/activate" ]; then
    echo "ERROR: reproduction environment not found at $REPO_ROOT/.venv_reproduction" >&2
    echo "       Submit this batch job from the battery-predictions-using-dl repository root." >&2
    exit 2
fi

REPRO_DIR="$REPO_ROOT/project/src/reproduction"
if [ ! -d "$REPRO_DIR" ]; then
    echo "ERROR: reproduction directory not found at $REPRO_DIR" >&2
    echo "       Submit this batch job from the battery-predictions-using-dl repository root." >&2
    exit 2
fi

source "$REPO_ROOT/.venv_reproduction/bin/activate"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Run from the paper reproduction directory because the released paper code
# loads data/raw_feature/... relative to the current working directory.
cd "$REPRO_DIR"

DRIVER="${NOISE_DRIVER:-run_pouch_oracle_noise_sensitivity.py}"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/pouch_noise_sensitivity_results}"
MAX_PARALLEL="${MAX_PARALLEL:-12}"
NOISE_SIGMAS="${NOISE_SIGMAS:-0 0.001 0.005 0.01 0.02 0.05}"
NOISE_SEEDS="${NOISE_SEEDS:-0 1 2 3 4 5 6 7 8 9}"
NOISE_MODES="${NOISE_MODES:-test both}"
mkdir -p "$OUT_ROOT/logs"

if [ ! -f "$DRIVER" ]; then
    echo "ERROR: noise driver not found: $DRIVER" >&2
    exit 2
fi

python - <<'PY'
import numpy as np, sklearn, optuna
print("NumPy:", np.__version__)
print("scikit-learn:", sklearn.__version__)
print("Optuna:", optuna.__version__)
PY

echo "Repository root: $REPO_ROOT"
echo "Working directory: $PWD"
echo "Driver: $DRIVER"
echo "Output: $OUT_ROOT"
echo "Sigmas: $NOISE_SIGMAS"
echo "Seeds: $NOISE_SEEDS"
echo "Modes: $NOISE_MODES"

# Recreate the exact post-CV RNG state once and verify that the custom clean
# evaluator still reproduces ~9.13% / 6.35% before launching perturbations.
python -u "$DRIVER" --mode prepare --out-dir "$OUT_ROOT"

read -r -a SIGMAS <<< "$NOISE_SIGMAS"
read -r -a SEEDS <<< "$NOISE_SEEDS"
read -r -a MODES <<< "$NOISE_MODES"

PIDS=()
NAMES=()
FAILED=0

wait_batch() {
    local i status
    for i in "${!PIDS[@]}"; do
        if wait "${PIDS[$i]}"; then
            echo "${NAMES[$i]} finished."
        else
            status=$?
            echo "ERROR: ${NAMES[$i]} failed with exit code $status" >&2
            FAILED=1
        fi
    done
    PIDS=()
    NAMES=()
}

for MODE in "${MODES[@]}"; do
    for SIGMA in "${SIGMAS[@]}"; do
        # sigma=0 is deterministic, so one seed is sufficient.
        if awk "BEGIN {exit !($SIGMA == 0)}"; then
            ACTIVE_SEEDS=(0)
        else
            ACTIVE_SEEDS=("${SEEDS[@]}")
        fi

        for SEED in "${ACTIVE_SEEDS[@]}"; do
            TAG="${MODE}_sigma_${SIGMA}_seed_${SEED}"
            python -u "$DRIVER" \
                --mode run \
                --out-dir "$OUT_ROOT" \
                --noise-mode "$MODE" \
                --noise-sigma "$SIGMA" \
                --noise-seed "$SEED" \
                >"$OUT_ROOT/logs/${TAG}.out" 2>"$OUT_ROOT/logs/${TAG}.err" &
            PIDS+=("$!")
            NAMES+=("$TAG")

            if [ "${#PIDS[@]}" -ge "$MAX_PARALLEL" ]; then
                wait_batch
                if [ "$FAILED" -ne 0 ]; then
                    exit 1
                fi
            fi
        done
    done
done

if [ "${#PIDS[@]}" -gt 0 ]; then
    wait_batch
fi
if [ "$FAILED" -ne 0 ]; then
    exit 1
fi

python -u "$DRIVER" --mode aggregate --out-dir "$OUT_ROOT"
echo "Noise experiment completed: $OUT_ROOT/noise_summary_by_level.csv"
