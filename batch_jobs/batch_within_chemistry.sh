#!/bin/bash
#BSUB -J prediction_within_chemistry
#BSUB -o outputs/prediction_within_chemistry_%J.out
#BSUB -e outputs/prediction_within_chemistry_%J.err
#BSUB -n 24
#BSUB -R "span[hosts=1]"
#BSUB -q hpcintro
#BSUB -W 04:00
#BSUB -R "rusage[mem=2GB]"
#BSUB -M 2GB

set -e
module load python3/3.13.11
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
mkdir -p outputs

python3 -u project/src/report/prediction/search_within_chemistry.py --workers 24
