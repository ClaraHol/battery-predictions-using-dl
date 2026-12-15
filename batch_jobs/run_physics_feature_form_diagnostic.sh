#!/bin/bash
#BSUB -J physics_form_diagnostic
#BSUB -o outputs/physics_form_diagnostic_%J.out
#BSUB -e outputs/physics_form_diagnostic_%J.err
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 01:00
#BSUB -R "rusage[mem=4GB]"
#BSUB -M 4GB

module load python3/3.13.11
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p outputs

# IMPORTANT: point COHORT_FILE at analysis_cells.csv from the definitive
# final matched representation benchmark. This guarantees the exact same
# 280-cell cohort used in the PCA/raw/physics comparison.
COHORT_FILE="project/src/oracle/final_representation_comparison/analysis_cells.csv"

python3 -u project/src/oracle/compare_physics_feature_forms.py \
    --mlp project/models/inference_results/mlp_v3/experimental_inference_mlp3_all.csv \
    --nsf project/models/inference_results/nsf_v3_direct/experimental_inference_nsf3_all.csv \
    --cohort-file "$COHORT_FILE" \
    --output-dir project/models/oracle2/physics_feature_form_diagnostic \
    --schemes within loco \
    --models ridge svr_rbf \
    --targets log10 raw \
    --n-jobs 8
