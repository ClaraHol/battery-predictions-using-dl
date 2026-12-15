#!/usr/bin/env bash
#BSUB -J oracle2_loco_mlp
#BSUB -o outputs/oracle2_loco_mlp_%J.out
#BSUB -e outputs/oracle2_loco_mlp_%J.err
#BSUB -n 1
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 02:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB

set -euo pipefail

module load python3/3.13.11
source .venv/bin/activate

# Prevent numerical libraries from spawning extra threads when this job only
# requests one LSF CPU slot.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

INPUT_CSV="project/models/inference_results/mlp_v3/experimental_inference_mlp3_all.csv"
OUTPUT_DIR="project/models/oracle2/loco_mlp"

mkdir -p "$OUTPUT_DIR"

python3 -u -m project.src.oracle.oracle2.run_loco \
    "$INPUT_CSV" \
    --output-dir "$OUTPUT_DIR"
