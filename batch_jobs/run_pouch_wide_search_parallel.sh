#!/bin/bash
#BSUB -J pouch_oracle_wide
#BSUB -o outputs/pouch_oracle_wide_%J.out
#BSUB -e outputs/pouch_oracle_wide_%J.err
#BSUB -n 9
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

DRIVER="${WIDE_DRIVER:-run_pouch_oracle_wide_search.py}"
PROFILE="${WIDE_PROFILE:-broad_v1}"
N_SHARDS="${N_SHARDS:-8}"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/pouch_wide_search_results}"
mkdir -p "$OUT_ROOT/logs"

if [ ! -f "$DRIVER" ]; then
    echo "ERROR: wide-search driver not found at $REPRO_DIR/$DRIVER" >&2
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
echo "Profile: $PROFILE"
echo "Shards: $N_SHARDS"
echo "Output: $OUT_ROOT"

PIDS=()
NAMES=()

# Capture the exact post-paper-search NumPy RNG state concurrently with the
# broad CV grid. This state is used only for the final clean pouch comparison.
python -u "$DRIVER" \
    --mode prepare-paper-state \
    --profile "$PROFILE" \
    --out-dir "$OUT_ROOT" \
    >"$OUT_ROOT/logs/paper_state.out" 2>"$OUT_ROOT/logs/paper_state.err" &
PIDS+=("$!")
NAMES+=("paper_state")

for ((i=0; i<N_SHARDS; i++)); do
    python -u "$DRIVER" \
        --mode shard \
        --profile "$PROFILE" \
        --shard-index "$i" \
        --num-shards "$N_SHARDS" \
        --out-dir "$OUT_ROOT" \
        >"$OUT_ROOT/logs/shard_${i}.out" 2>"$OUT_ROOT/logs/shard_${i}.err" &
    PIDS+=("$!")
    NAMES+=("shard_${i}")
done

FAILED=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "${NAMES[$i]} finished successfully."
    else
        status=$?
        echo "ERROR: ${NAMES[$i]} failed with exit code $status" >&2
        FAILED=1
    fi
done

if [ "$FAILED" -ne 0 ]; then
    echo "At least one wide-search worker failed; not finalizing." >&2
    exit 1
fi

python -u "$DRIVER" \
    --mode finalize \
    --profile "$PROFILE" \
    --num-shards "$N_SHARDS" \
    --out-dir "$OUT_ROOT"

echo "Wide hyperparameter experiment completed: $OUT_ROOT/wide_search_summary.csv"
