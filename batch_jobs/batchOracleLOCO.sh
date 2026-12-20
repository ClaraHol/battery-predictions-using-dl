#!/bin/bash
#BSUB -J OracleFull
#BSUB -o outputs/OracleLOCO_%J.out
#BSUB -e outputs/OracleLOCO_%J.err
#BSUB -q hpcintro
#BSUB -n 24
#BSUB -R "span[hosts=1]"
#BSUB -W 04:00
#BSUB -M 2GB

# Submit from batch_jobs. Independent folds run in separate processes.
set -euo pipefail
ROOT="${ORACLE_ROOT:-/zhome/e3/5/167986/Desktop/battery-predictions-using-dl}"
cd "$ROOT/project/src/report"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONNOUSERSITE=1
runner="$ROOT/project/src/report/oracle/run_oracle_loco.py"
if [[ ! -f "$runner" ]]; then
    runner="$ROOT/project/src/report/oracle_loco/run_oracle_loco.py"
fi
echo "Running $runner"
exec "$ROOT/.venv_reproduction/bin/python" -u "$runner" \
    --mode full --trials 192 --workers "${LSB_DJOB_NUMPROC:-24}"