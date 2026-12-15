#BSUB -J ProcessPouch[1-8]
#BSUB -o outputs/ProcessPouch_%J_%I.out
#BSUB -e outputs/ProcessPouch_%J_%I.err
#BSUB -n 1
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 1:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB

module load python3/3.13.11
source .venv/bin/activate

CELL_TYPES=(PA-b1 PA-b2 PA-b3 PB-b1 PB-b2 PC-b1 PC-b2 PD)
export POUCH_CELL_TYPE=${CELL_TYPES[$((LSB_JOBINDEX - 1))]}

python -u project/src/data/data_processing2/pouch_cells/process_pouch_cells.py
