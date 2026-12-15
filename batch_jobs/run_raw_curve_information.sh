#!/bin/bash
#BSUB -J raw_curve_info
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 01:00
#BSUB -o outputs/raw_curve_info_%J.out
#BSUB -e outputs/raw_curve_info_%J.err

set -euo pipefail

# Submit from the repository root.  The script deliberately does not change dir.
source .venv/bin/activate

INPUT="project/models/inference_results/raw_v1/experimental_inference_raw100_all.csv"
OUT="project/src/inference_analysis/raw_curve_information"
SCRIPT="project/src/inference_analysis/benchmark_raw_curve_oracle.py"

for f in "$SCRIPT" "$INPUT"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: missing $f" >&2
        exit 1
    fi
done

mkdir -p "$OUT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u "$SCRIPT" \
    --input "$INPUT" \
    --output-dir "$OUT" \
    --representations states change \
    --models ridge pls krr_rbf mlp \
    --target log10 \
    --n-jobs 8 \
    --resume

echo "Raw two-curve information benchmark complete: $OUT"
