#!/bin/bash
#BSUB -J "ValidationInference[1-9]"
#BSUB -o outputs/ValidationInference_%J_%I.out
#BSUB -e outputs/ValidationInference_%J_%I.err
#BSUB -q hpcintro
#BSUB -n 24
#BSUB -R "span[hosts=1]"
#BSUB -W 02:00
#BSUB -R "rusage[mem=2GB]"
#BSUB -M 2GB

set -euo pipefail

module load python3/3.13.11
source .venv/bin/activate

CHEMISTRIES=(25R HG2 M1A MJ1 PA PBC PD VTC5A VTC6)
CHEM=${CHEMISTRIES[$((LSB_JOBINDEX - 1))]}

# One Python process per chemistry; allow PyTorch CPU operations to use
# the allocated cores rather than starting multiple inference processes.
export OMP_NUM_THREADS="${LSB_DJOB_NUMPROC:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"

python3 -u project/src/inferencer/inference_analysis/compare_validation_inference.py \
    --chemistry "$CHEM" \
    --generation both \
    --n-samples 5000 \
    --batch-size 16 \
    --device cpu \
    --output-dir project/models/report/validation_inference/full_matched_5000
