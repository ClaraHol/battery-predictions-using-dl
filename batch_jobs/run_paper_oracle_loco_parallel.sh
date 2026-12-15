#!/bin/bash
#BSUB -J paper_oracle_loco
#BSUB -o outputs/paper_oracle_loco_%J.out
#BSUB -e outputs/paper_oracle_loco_%J.err
#BSUB -n 6
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 01:00
#BSUB -R "rusage[mem=3GB]"
#BSUB -M 3GB

set -euo pipefail

# Run this job from the paper reproduction project root, i.e. the directory
# containing data/raw_feature/.
#
# Override ORACLE_SCRIPT when submitting if the script lives elsewhere:
#   bsub -env "all,ORACLE_SCRIPT=path/to/run_paper_oracle_loco_exact.py" < run_paper_oracle_loco_parallel.sh

mkdir -p outputs

# Paper reproduction environment. Adjust only if your local path differs.
if [ -f ".venv_reproduction/bin/activate" ]; then
    source .venv_reproduction/bin/activate
fi

ORACLE_SCRIPT="${ORACLE_SCRIPT:-project/src/reproduction/run_paper_oracle_loco_exact.py}"
if [ ! -f "$ORACLE_SCRIPT" ]; then
    if [ -f "run_paper_oracle_loco_exact.py" ]; then
        ORACLE_SCRIPT="run_paper_oracle_loco_exact.py"
    else
        echo "ERROR: Could not find run_paper_oracle_loco_exact.py" >&2
        echo "Set ORACLE_SCRIPT to its path before submitting." >&2
        exit 2
    fi
fi

# Avoid nested BLAS/OpenMP parallelism. Parallelism is across outer chemistry folds.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

OUT_ROOT="${OUT_ROOT:-paper_oracle_loco_exact_parallel}"
mkdir -p "$OUT_ROOT"

echo "Python: $(python --version 2>&1)"
echo "Oracle script: $ORACLE_SCRIPT"
echo "Output root: $OUT_ROOT"
python - <<'PY'
import numpy as np, sklearn, optuna
print("NumPy:", np.__version__)
print("scikit-learn:", sklearn.__version__)
print("Optuna:", optuna.__version__)
PY

# -----------------------------------------------------------------------------
# 1. Exact pouch reproduction gate, serial.
# -----------------------------------------------------------------------------
echo
echo "================================================================================"
echo "POUCH REPRODUCTION GATE"
echo "================================================================================"
POUCH_OUT="$OUT_ROOT/pouch_job"
python -u "$ORACLE_SCRIPT" --heldout POUCH --out-dir "$POUCH_OUT"

echo
echo "POUCH reproduction passed. Launching six public LOCO folds in parallel."

# -----------------------------------------------------------------------------
# 2. Public chemistry folds, one process/core each.
# -----------------------------------------------------------------------------
CHEMISTRIES=(25R HG2 M1A MJ1 VTC5A VTC6)
PIDS=()

for CHEM in "${CHEMISTRIES[@]}"; do
    FOLD_OUT="$OUT_ROOT/${CHEM}_job"
    LOG_OUT="outputs/paper_oracle_loco_${CHEM}_${LSB_JOBID:-local}.out"
    LOG_ERR="outputs/paper_oracle_loco_${CHEM}_${LSB_JOBID:-local}.err"

    echo "Starting $CHEM -> $FOLD_OUT"
    python -u "$ORACLE_SCRIPT" \
        --heldout "$CHEM" \
        --out-dir "$FOLD_OUT" \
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
        FAILED=1
    fi
done

if [ "$FAILED" -ne 0 ]; then
    echo "At least one public fold failed. Not creating a combined summary." >&2
    exit 1
fi

# -----------------------------------------------------------------------------
# 3. Merge independent per-fold summaries. No concurrent writers touched this file.
# -----------------------------------------------------------------------------
python - "$OUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1])
locations = {
    "POUCH": root / "pouch_job" / "pouch" / "summary.json",
    "25R": root / "25R_job" / "25r" / "summary.json",
    "HG2": root / "HG2_job" / "hg2" / "summary.json",
    "M1A": root / "M1A_job" / "m1a" / "summary.json",
    "MJ1": root / "MJ1_job" / "mj1" / "summary.json",
    "VTC5A": root / "VTC5A_job" / "vtc5a" / "summary.json",
    "VTC6": root / "VTC6_job" / "vtc6" / "summary.json",
}

rows = []
for chem, path in locations.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing {chem} summary: {path}")
    with path.open() as f:
        rows.append(json.load(f))

df = pd.DataFrame(rows)
order = ["POUCH", "25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6"]
df["_order"] = df["heldout"].map({x: i for i, x in enumerate(order)})
df = df.sort_values("_order").drop(columns="_order")

out = root / "loco_summary.csv"
df.to_csv(out, index=False)

print("\n" + "=" * 88)
print("COMBINED LOCO SUMMARY")
print("=" * 88)
show = [
    c for c in [
        "heldout", "cell_mape", "group_mape", "group_metric",
        "alpha_f_sbi", "C_f_ope", "epsilon_f_ope", "l1_ratio",
        "cv_cell_mape",
    ] if c in df.columns
]
print(df[show].to_string(index=False))
print(f"\nSaved: {out}")
PY

echo
echo "All LOCO folds completed successfully."
