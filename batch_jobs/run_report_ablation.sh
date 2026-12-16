#!/bin/bash
#BSUB -J "report_ablation[1-9]%3"
#BSUB -o outputs/report_ablation_%J_%I.out
#BSUB -e outputs/report_ablation_%J_%I.err
#BSUB -n 8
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

chemistries=(25R HG2 M1A MJ1 PA PBC PD VTC5A VTC6)
chemistry=${chemistries[$((${LSB_JOBINDEX:?Missing LSF array index} - 1))]}

python3 -u project/src/report/curve_fitting/simulate_report_ablation.py \
    --chemistry "$chemistry" \
    --n 2000 \
    --workers "${LSB_DJOB_NUMPROC:-8}"
