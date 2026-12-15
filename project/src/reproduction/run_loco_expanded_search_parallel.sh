#!/bin/bash
#BSUB -J outputs/loco_oracle_expanded
#BSUB -o outputs/loco_oracle_expanded_%J.out
#BSUB -e loco_oracle_expanded_%J.err
#BSUB -n 7
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 02:00
#BSUB -R "rusage[mem=3GB]"
#BSUB -M 3GB

set -euo pipefail

# Submit from the battery-predictions-using-dl repository root, matching the
# working LOCO launch convention.
REPO_ROOT="${LS_SUBCWD:-$PWD}"

if [ ! -f "$REPO_ROOT/.venv_reproduction/bin/activate" ]; then
    echo "ERROR: reproduction environment not found at $REPO_ROOT/.venv_reproduction" >&2
    echo "       Submit this batch job from the battery-predictions-using-dl repository root." >&2
    exit 2
fi

REPRO_DIR="$REPO_ROOT/project/src/reproduction"
if [ ! -d "$REPRO_DIR" ]; then
    echo "ERROR: reproduction directory not found at $REPRO_DIR" >&2
    exit 2
fi

source "$REPO_ROOT/.venv_reproduction/bin/activate"

# One process per chemistry; prevent BLAS/OpenMP from creating nested threads.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$REPRO_DIR"

DRIVER="${EXPANDED_LOCO_DRIVER:-run_loco_oracle_expanded_search.py}"
PROFILE="${EXPANDED_LOCO_PROFILE:-broad_v1}"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/loco_expanded_hyperparameter_results}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-25}"
mkdir -p "$OUT_ROOT/logs"

if [ ! -f "$DRIVER" ]; then
    echo "ERROR: expanded LOCO driver not found at $REPRO_DIR/$DRIVER" >&2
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
echo "Grid profile: $PROFILE"
echo "Output root: $OUT_ROOT"
echo "Parallelism: one independent process per chemistry"

# Each process writes only to its own chemistry subdirectory. No process shares
# NumPy RNG state, paper preprocessing globals, checkpoints, or prediction files.
CHEMISTRIES=(25R HG2 M1A MJ1 VTC5A VTC6 POUCH)
PIDS=()

for CHEM in "${CHEMISTRIES[@]}"; do
    LOG_OUT="$OUT_ROOT/logs/${CHEM}.out"
    LOG_ERR="$OUT_ROOT/logs/${CHEM}.err"

    echo "Starting $CHEM"
    python -u "$DRIVER" \
        --heldout "$CHEM" \
        --profile "$PROFILE" \
        --out-dir "$OUT_ROOT" \
        --checkpoint-every "$CHECKPOINT_EVERY" \
        >"$LOG_OUT" 2>"$LOG_ERR" &
    PIDS+=("$!")
done

FAILED=0
for I in "${!CHEMISTRIES[@]}"; do
    CHEM="${CHEMISTRIES[$I]}"
    PID="${PIDS[$I]}"
    if wait "$PID"; then
        echo "$CHEM finished successfully."
    else
        STATUS=$?
        echo "ERROR: $CHEM failed with exit code $STATUS" >&2
        echo "       See $OUT_ROOT/logs/${CHEM}.err" >&2
        FAILED=1
    fi
done

if [ "$FAILED" -ne 0 ]; then
    echo "At least one chemistry failed. Successful folds remain saved and are resumable." >&2
    echo "Re-submit the same job after fixing the error; completed expanded trials are checkpointed." >&2
    exit 1
fi

python -u "$DRIVER" \
    --aggregate \
    --profile "$PROFILE" \
    --out-dir "$OUT_ROOT"

echo
echo "Expanded LOCO sweep completed successfully."
echo "Summary: $OUT_ROOT/loco_expanded_summary.csv"
echo "Chosen parameters: $OUT_ROOT/loco_expanded_chosen_parameters.csv"
