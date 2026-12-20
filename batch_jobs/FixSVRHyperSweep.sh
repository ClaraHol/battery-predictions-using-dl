#!/bin/bash
#BSUB -J "svr[1-3]"
#BSUB -o outputs/SVR_hyp%J_%I.out
#BSUB -e outputs/SVR_hyp%J_%I.err
#BSUB -n 24
#BSUB -R "span[hosts=1]"
#BSUB -q hpcintro
#BSUB -W 02:00
#BSUB -M 2GB

# Submit from batch_jobs with bsub < batchPrediction.sh
set -eo pipefail
cd /zhome/e3/5/167986/Desktop/battery-predictions-using-dl
module load python3/3.13.11
source .venv/bin/activate
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

case "$LSB_JOBINDEX" in
    1) regime=loco ;;
    2) regime=loocv ;;
    3) regime=within_chemistry ;;
    *) exit 2 ;;
esac
src=project/src/report/prediction
dest=project/models/report/prediction/$regime
test -f "$dest/run_config.json" || { echo "Missing prior results in $dest"; exit 1; }
stage=$(mktemp -d "$dest/.running.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

echo "Updating SVR for $regime"
python3 -u "$src/search_$regime.py" --models SVR --workers "${LSB_DJOB_NUMPROC:-24}" --output-dir "$stage"
python3 "$src/merge_svr.py" "$stage"
