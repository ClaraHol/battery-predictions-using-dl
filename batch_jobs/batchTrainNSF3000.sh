#!/bin/bash
#BSUB -J NSFTest3000[1-9]
#BSUB -o outputs/NSFTest3000_%J_%I.out
#BSUB -e outputs/NSFTest3000_%J_%I.err
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 02:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB

set -euo pipefail

module load python3/3.13.11
source .venv/bin/activate
mkdir -p outputs

CHEMISTRIES=(25R HG2 M1A MJ1 PA PBC PD VTC5A VTC6)
CHEM=${CHEMISTRIES[$((LSB_JOBINDEX - 1))]}

SIM_DIR="project/models/simulation_experiments/capacity_stratified/simulations"
OUTPUT_ROOT="project/models/SBI_models/test_3000"
MAX_EPOCHS=${MAX_EPOCHS:-5000}

# Use the most relevant 3k revised simulation set for each chemistry.
case "$CHEM" in
    25R)
        CANDIDATES=(
            "$SIM_DIR/capacity_stratified_25R_simulated_dsp_tail_n14p0.pt"
            "$SIM_DIR/capacity_stratified_25R_n3000_simulated_dsp_tail_n14p0.pt"
        )
        ;;
    MJ1)
        CANDIDATES=(
            "$SIM_DIR/capacity_stratified_MJ1_simulated_initial_voltage.pt"
            "$SIM_DIR/capacity_stratified_MJ1_n3000_simulated_initial_voltage.pt"
            "$SIM_DIR/capacity_stratified_MJ1_simulated.pt"
            "$SIM_DIR/capacity_stratified_MJ1_n3000_simulated.pt"
        )
        ;;
    *)
        CANDIDATES=(
            "$SIM_DIR/capacity_stratified_${CHEM}_simulated.pt"
            "$SIM_DIR/capacity_stratified_${CHEM}_n3000_simulated.pt"
        )
        ;;
esac

DATASET=""
for candidate in "${CANDIDATES[@]}"; do
    if [[ -f "$candidate" ]]; then
        DATASET="$candidate"
        break
    fi
done

if [[ -z "$DATASET" ]]; then
    echo "Could not find 3k full-curve dataset for $CHEM." >&2
    echo "Checked:" >&2
    printf '  %s\n' "${CANDIDATES[@]}" >&2
    echo "Available matching files:" >&2
    find "$SIM_DIR" -maxdepth 1 -type f -name "*${CHEM}*simulated*.pt" -print >&2 || true
    exit 1
fi

echo "Chemistry: $CHEM"
echo "Dataset:   $DATASET"
echo "Output:    $OUTPUT_ROOT/$CHEM"

python -u project/src/models/train_production_NSFs.py \
    --chemistry "$CHEM" \
    --dataset "$DATASET" \
    --max-epochs "$MAX_EPOCHS" \
    --output-root "$OUTPUT_ROOT"
