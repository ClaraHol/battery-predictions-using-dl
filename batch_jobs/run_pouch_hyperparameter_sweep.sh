#!/bin/bash
#BSUB -J oracle_cv_metric_sweep
#BSUB -o outputs/oracle_cv_metric_sweep_%J.out
#BSUB -e outputs/oracle_cv_metric_sweep_%J.err
#BSUB -n 12
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 01:00
#BSUB -R "rusage[mem=2GB]"
#BSUB -M 2GB

set -euo pipefail

module load python3/3.13.11
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p outputs

TRIALS_CSV="${TRIALS_CSV:-project/models/oracle2/paper_oracle_nested_hyperparams/heldout_pouch/hyperparameter_trials.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-/work3/s214728/battery-predictions/models/oracle2/validation_metric_sweep}"
WORKERS="${WORKERS:-12}"

KFOLD_SCRIPT="project/src/oracle/oracle2/original_paper_data_preparation_k_fold.py"
CASE1_PREP="project/src/oracle/oracle2/original_paper_case1_data_preparation.py"
DATA_DIR="/work3/claho/battery_datasets/pouch_cells/raw_feature_data"

for f in "$TRIALS_CSV" "$KFOLD_SCRIPT" "$CASE1_PREP"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: required file not found: $f" >&2
        echo "Current directory: $(pwd)" >&2
        exit 2
    fi
done

if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: data directory not found: $DATA_DIR" >&2
    exit 2
fi

python3 -u -m project.src.oracle.oracle2.run_validation_metric_sweep \
    --trials-csv "$TRIALS_CSV" \
    --output-dir "$OUTPUT_DIR" \
    --data-dir "$DATA_DIR" \
    --kfold-script "$KFOLD_SCRIPT" \
    --case1-prep "$CASE1_PREP" \
    --max-workers "$WORKERS"
