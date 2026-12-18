#!/bin/bash
#BSUB -J "NSFInference[1-2]"
#BSUB -o outputs/NSFInference_%J_%I.out
#BSUB -e outputs/NSFInference_%J_%I.err
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -q hpcintro
#BSUB -W 02:00
#BSUB -R "rusage[mem=4GB]"
#BSUB -M 4GB

set -euo pipefail

module load python3/3.13.11
source .venv/bin/activate

export OMP_NUM_THREADS="${LSB_DJOB_NUMPROC:-4}"
export MKL_NUM_THREADS="${LSB_DJOB_NUMPROC:-4}"
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SCRIPTS=(
    extract_features_nsf_original.py
    extract_features_nsfv3.py
)

SCRIPT=${SCRIPTS[$((LSB_JOBINDEX - 1))]}

echo "Running ${SCRIPT}"
echo "Started: $(date)"

python3 -u "project/src/data/data_processing2/${SCRIPT}" \
    --n-posterior-samples 50000

echo "Finished: $(date)"