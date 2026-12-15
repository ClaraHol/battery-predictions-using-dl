#!/bin/bash
#BSUB -J final_repr_compare
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 00:30
#BSUB -o outputs/final_repr_compare_%J.out
#BSUB -e outputs/final_repr_compare_%J.err

set -euo pipefail

# Submit from the repository root.  The script does not change directory.
source .venv/bin/activate

SCRIPT="project/src/inference_analysis/benchmark_final_representation_comparison.py"
OUT="project/src/inference_analysis/final_representation_comparison"

MLP="project/models/inference_results/mlp_v3/experimental_inference_mlp3_all.csv"
NSF="project/models/inference_results/nsf_v3_direct/experimental_inference_nsf3_all.csv"
PCA="project/models/inference_results/pca_v1/experimental_inference_pca14_all.csv"
EMBEDDED="project/models/inference_results/raw_v1/experimental_inference_raw100_all.csv"
VD="project/models/inference_results/voltage_duration_v1/experimental_inference_voltage_duration101_all.csv"

for f in "$SCRIPT" "$MLP" "$NSF" "$PCA" "$EMBEDDED" "$VD"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: missing $f" >&2
        exit 1
    fi
done

mkdir -p outputs "$OUT"

# joblib parallelizes hyperparameter candidates. Avoid nested BLAS threading.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u "$SCRIPT" \
    --mlp "$MLP" \
    --nsf "$NSF" \
    --pca "$PCA" \
    --embedded "$EMBEDDED" \
    --voltage-duration "$VD" \
    --output-dir "$OUT" \
    --schemes within loco \
    --form states \
    --models ridge pls krr_rbf svr_rbf \
    --target log10 \
    --n-jobs 8

echo "Final representation comparison complete: $OUT"
