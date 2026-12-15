#BSUB -J PriorDesign[1-4]
#BSUB -o outputs/PriorDesign_%J_%I.out
#BSUB -e outputs/PriorDesign_%J_%I.err
#BSUB -n 1
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 2:00
#BSUB -R "rusage[mem=4GB]"
#BSUB -M 4GB

module load python3/3.13.11
source .venv/bin/activate

CHEMISTRIES=(25R VTC5A VTC6 PA)
CHEM=${CHEMISTRIES[$((LSB_JOBINDEX - 1))]}

python -u project/src/data/data_processing2/design_capacity_supported_priors.py --chemistry "$CHEM"
