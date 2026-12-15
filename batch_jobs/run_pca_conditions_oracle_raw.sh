#!/bin/bash
#BSUB -J pca_conditions
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 01:00
#BSUB -o outputs/pca_conditions_%J.out
#BSUB -e outputs/pca_conditions_%J.err

set -euo pipefail

# Submit from the repository root.  This script does not change directory.
#   bsub < project/src/inference_analysis/run_pca_conditions_oracle.sh

source .venv/bin/activate

INPUT="project/models/inference_results/pca_v1/experimental_inference_pca14_all.csv"
SCRIPT="project/src/inference_analysis/benchmark_pca_conditions_oracle.py"
OUT="project/src/inference_analysis/pca_conditions_oracle"

for f in "$SCRIPT" "$INPUT"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: missing $f" >&2
        exit 1
    fi
done

mkdir -p "$OUT" outputs

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u "$SCRIPT" \
    --input "$INPUT" \
    --output-dir "$OUT" \
    --condition-encoding raw \
    --schemes cell \
    --models ridge pls krr_rbf svr_rbf \
    --feature-modes pca conditions combined residual \
    --target log10 \
    --n-jobs 8 \
    --resume

echo "PCA + conditions Oracle complete: $OUT"
