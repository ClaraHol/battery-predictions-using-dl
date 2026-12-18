#!/bin/bash
#BSUB -J "SimValidation7030[1-9]"
#BSUB -o outputs/SimValidation7030_%J_%I.out
#BSUB -e outputs/SimValidation7030_%J_%I.err
#BSUB -n 24
#BSUB -R "span[hosts=1]"
#BSUB -q hpcintro
#BSUB -W 02:00
#BSUB -R "rusage[mem=2GB]"
#BSUB -M 2GB

set -euo pipefail

module load python3/3.13.11
source .venv/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

CHEMISTRIES=(25R HG2 M1A MJ1 PA PBC PD VTC5A VTC6)
CHEM=${CHEMISTRIES[$((LSB_JOBINDEX - 1))]}

python -u project/src/simulation_experiments/simulate_validation_parameters.py \
    --chemistry "$CHEM" \
    --workers "${LSB_DJOB_NUMPROC:-16}"
