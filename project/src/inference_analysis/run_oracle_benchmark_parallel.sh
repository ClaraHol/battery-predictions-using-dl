#!/bin/bash
#BSUB -J pca_oracle
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 01:00
#BSUB -o outputs/pca_oracle_%J.out
#BSUB -e outputs/pca_oracle_%J.err

set -euo pipefail

# Run from the repository root:
#   bsub < project/src/inference_analysis/run_pca_oracle_parallel.sh

module load python3/3.13.11
source .venv/bin/activate

mkdir -p outputs
mkdir -p project/src/inference_analysis/pca_oracle

INPUT="project/models/inference_results/pca_v1/experimental_inference_pca14_all.csv"
SCRIPT="project/src/inference_analysis/benchmark_pca_oracle.py"
OUT="project/src/inference_analysis/pca_oracle"

for f in "$SCRIPT" "$INPUT"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: missing $f" >&2
        exit 1
    fi
done

# joblib parallelizes hyperparameter candidates. Keep BLAS single-threaded so
# the 8 allocated cores are not oversubscribed.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python3 -u "$SCRIPT" \
    --input "$INPUT" \
    --output-dir "$OUT" \
    --models ridge elasticnet pls krr_rbf svr_rbf mlp \
    --schemes within condition loco \
    --feature-modes physical conditions combined residual interaction \
    --target log10 \
    --n-jobs 8 \
    --resume

echo "PCA Oracle benchmark complete: $OUT"
