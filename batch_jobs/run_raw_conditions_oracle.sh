#!/bin/bash
#BSUB -J raw_conditions_oracle
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 02:00
#BSUB -o outputs/raw_conditions_oracle_%J.out
#BSUB -e outputs/raw_conditions_oracle_%J.err

set -euo pipefail

# Submit from the repository root:
#   bsub < project/src/inference_analysis/run_raw_conditions_oracle.sh

source .venv/bin/activate

INPUT="project/models/inference_results/raw_v1/experimental_inference_raw100_all.csv"
SCRIPT="project/src/inference_analysis/benchmark_raw_conditions_oracle.py"
OUT="project/src/inference_analysis/raw_conditions_oracle"

for f in "$SCRIPT" "$INPUT"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: missing $f" >&2
        exit 1
    fi
done

mkdir -p "$OUT" outputs

# joblib parallelizes hyperparameter candidates.  Keep BLAS libraries
# single-threaded so the 8 allocated cores are not oversubscribed.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u "$SCRIPT" \
    --input "$INPUT" \
    --output-dir "$OUT" \
    --representations states \
    --feature-modes curves conditions combined residual \
    --models ridge pls krr_rbf svr_rbf \
    --schemes cell \
    --condition-encoding raw \
    --target log10 \
    --n-jobs 8 \
    --resume

echo "Raw-curve + conditions Oracle benchmark complete: $OUT"
