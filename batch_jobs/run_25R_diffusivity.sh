#!/bin/bash
#BSUB -J report_25R_diffusivity
#BSUB -o outputs/report_25R_diffusivity_%J.out
#BSUB -e outputs/report_25R_diffusivity_%J.err
#BSUB -n 24
#BSUB -R "span[hosts=1]"
#BSUB -q hpcintro
#BSUB -W 01:00
#BSUB -M 2GB

set -e
module load python3/3.13.11
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python3 -u project/src/report/curve_fitting/simulate_25R_diffusivity.py \
    --n 2000 \
    --workers "${LSB_DJOB_NUMPROC:-8}"
