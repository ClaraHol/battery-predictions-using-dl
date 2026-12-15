#!/bin/bash
#BSUB -J MLPProd50k[1-9]
#BSUB -o outputs/MLPProd50k_%J_%I.out
#BSUB -e outputs/MLPProd50k_%J_%I.err
#BSUB -n 8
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

SIM_TAG="production_70_30_v1"
SIM_DIR="project/models/simulation_experiments/capacity_stratified/simulations"
DATASET="$SIM_DIR/capacity_stratified_${CHEM}_n50000_simulated_${SIM_TAG}.pt"
OUTPUT_ROOT="project/models/MLP_models/production"

MAX_EPOCHS=${MAX_EPOCHS:-1000}
PATIENCE=${PATIENCE:-30}
BATCH_SIZE=${BATCH_SIZE:-1024}

if [[ ! -f "$DATASET" ]]; then
    echo "Missing production simulation file: $DATASET" >&2
    exit 1
fi

echo "============================================================"
echo "Production MLP training"
echo "Chemistry:  $CHEM"
echo "Dataset:    $DATASET"
echo "Output:     $OUTPUT_ROOT/$CHEM"
echo "Max epochs: $MAX_EPOCHS"
echo "Patience:   $PATIENCE"
echo "Batch size: $BATCH_SIZE"
echo "============================================================"

python -u project/src/models/train_production_MLPs.py \
    --chemistry "$CHEM" \
    --dataset "$DATASET" \
    --simulation-tag "$SIM_TAG" \
    --max-epochs "$MAX_EPOCHS" \
    --patience "$PATIENCE" \
    --batch-size "$BATCH_SIZE" \
    --output-root "$OUTPUT_ROOT"
