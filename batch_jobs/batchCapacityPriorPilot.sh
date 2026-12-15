#BSUB -J CapacityPriorPilot[1-3]
#BSUB -o outputs/CapacityPriorPilot_%J_%I.out
#BSUB -e outputs/CapacityPriorPilot_%J_%I.err
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 01:00
#BSUB -R "rusage[mem=4GB]"
#BSUB -M 4GB

module load python3/3.13.11
source .venv/bin/activate

CHEMISTRIES=(VTC6 VTC5A PA)
CHEM=${CHEMISTRIES[$((LSB_JOBINDEX - 1))]}

python -u project/src/simulation/SBI_construction/generate_capacity_prior_pilot.py \
    --chemistry "$CHEM" \
    --num-simulations 5000 \
    --chunk-size 250
