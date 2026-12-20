#!/bin/bash
#BSUB -J nearest_neighbors
#BSUB -o outputs/nearest_neighbors_%J.out
#BSUB -e outputs/nearest_neighbors_%J.err
#BSUB -q hpcintro
#BSUB -n 24
#BSUB -R "span[hosts=1]"
#BSUB -W 02:00
#BSUB -M 2GB

set -eo pipefail
cd /zhome/e3/5/167986/Desktop/battery-predictions-using-dl
module load python3/3.13.11
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

report=project/src/report/nearest_neighbor

python3 -u "$report/nearest_neighbor_analysis.py" --workers "${LSB_DJOB_NUMPROC:-8}"
python3 "$report/plot_nearest_neighbor_analysis.py"
python3 "$report/plot_physical_feature_pca.py"
