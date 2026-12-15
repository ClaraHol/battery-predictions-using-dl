#BSUB -J paper_oracle_nested_hyperparams
#BSUB -o outputs/paper_oracle_nested_hyperparams_%J.out
#BSUB -e outputs/paper_oracle_nested_hyperparams_%J.err
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 02:00
#BSUB -R "rusage[mem=4GB]"
#BSUB -M 4GB

module load python3/3.13.11
source .venv/bin/activate

# Parallelism is across the four OUTER holdout experiments. Keep BLAS/OpenMP
# single-threaded inside each worker to avoid oversubscribing the allocated CPUs.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p outputs

python3 -u -m project.src.oracle.oracle2.run_paper_oracle_hyperparam_parallel \
    --output-dir project/models/oracle2/paper_oracle_nested_hyperparams \
    --max-workers 4 \
    --max-trials 192
