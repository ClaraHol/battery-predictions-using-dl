#!/bin/bash
#BSUB -J SimProd7030[1-9]
#BSUB -o outputs/SimProd7030_%J_%I.out
#BSUB -e outputs/SimProd7030_%J_%I.err
#BSUB -n 16
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 06:00
#BSUB -R "rusage[mem=4GB]"
#BSUB -M 4GB

set -euo pipefail

module load python3/3.13.11
source .venv/bin/activate

mkdir -p outputs

CHEMISTRIES=(25R HG2 M1A MJ1 PA PBC PD VTC5A VTC6)
CHEM=${CHEMISTRIES[$((LSB_JOBINDEX - 1))]}

PARAM_TAG="production_v1"
OUTPUT_TAG="production_70_30_v1"
INPUT_PT="project/models/simulation_experiments/capacity_stratified/parameters/capacity_stratified_${CHEM}_n50000_${PARAM_TAG}.pt"

if [[ ! -f "$INPUT_PT" ]]; then
    echo "Missing sampled parameter file: $INPUT_PT" >&2
    exit 1
fi

# The Python simulator:
#   * loads the exact 50k screened theta values (never resamples)
#   * validates 0/70/30 capacity strata + initial-OCV screening
#   * runs the chemistry DFN for a 3*t_sim horizon
#   * saves full voltage/time curves and all screening metadata
#   * checkpoints each chunk; resubmission automatically reuses completed chunks
python -u project/src/simulation_experiments/simulate_production_parameters.py \
    --chemistry "$CHEM" \
    --input "$INPUT_PT" \
    --production-tag "$PARAM_TAG" \
    --tag "$OUTPUT_TAG" \
    --chunk-size 250
