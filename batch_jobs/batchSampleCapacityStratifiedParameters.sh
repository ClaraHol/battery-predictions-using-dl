#!/bin/bash
#BSUB -J CapProdSample[1-9]
#BSUB -o outputs/CapProdSample_%J_%I.out
#BSUB -e outputs/CapProdSample_%J_%I.err
#BSUB -n 1
#BSUB -q hpc
#BSUB -W 01:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB

set -euo pipefail

module load python3/3.13.11
source .venv/bin/activate

mkdir -p outputs

CHEMISTRIES=(25R HG2 M1A MJ1 PA PBC PD VTC5A VTC6)
CHEM=${CHEMISTRIES[$((LSB_JOBINDEX - 1))]}

# Production parameter sampling:
#   - 50,000 accepted draws per chemistry
#   - hard analytical-capacity support check: Q_inventory >= experimental Q_low
#   - hard initial equilibrium-OCV check
#   - chemistry-specific prior fixes are applied inside the sampler
#       * 25R: log10(D_s_p) >= -14
#       * M1A OCV check uses corrected 3.6 V upper cutoff
#   - within/above-capacity draws are retained in their natural conditional-prior
#     proportions (no artificial equal-stratum quota).
OUTPUT_PT="project/models/simulation_experiments/capacity_stratified/parameters/capacity_stratified_${CHEM}_n50000_production_v1.pt"
PARTIAL_PT="${OUTPUT_PT%.pt}.partial.pt"

RUN_STATE_ARGS=(--overwrite)
if [[ -f "$PARTIAL_PT" ]]; then
    echo "Resuming existing checkpoint: $PARTIAL_PT"
    RUN_STATE_ARGS=(--resume)
fi

python -u project/src/simulation_experiments/sample_capacity_stratified_parameters_prior_override.py \
    --chemistry "$CHEM" \
    --n 50000 \
    --sampling-mode stratified \
    --fractions 0,7,3 \
    --initial-voltage-check \
    --proposal-batch-size 500000 \
    --max-proposals 200000000 \
    --checkpoint-every-batches 5 \
    --tag production_v1 \
    "${RUN_STATE_ARGS[@]}"
