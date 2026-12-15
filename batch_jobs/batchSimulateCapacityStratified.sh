#!/bin/bash
#BSUB -J CapStratSim[1-9]
#BSUB -o outputs/CapStratSim_%J_%I.out
#BSUB -e outputs/CapStratSim_%J_%I.err
#BSUB -n 12
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 00:20
#BSUB -R "rusage[mem=2GB]"
#BSUB -M 2GB

module load python3/3.13.11
source .venv/bin/activate

CHEMISTRIES=(25R HG2 M1A MJ1 PA PBC PD VTC5A VTC6)
CHEM=${CHEMISTRIES[$((LSB_JOBINDEX - 1))]}

python -u project/src/simulation_experiments/simulate_capacity_stratified_parameters.py \
    --chemistry "$CHEM" \
    --chunk-size 250 \
    --overwrite
