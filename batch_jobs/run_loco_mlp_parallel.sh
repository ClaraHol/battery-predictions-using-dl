#BSUB -J oracle2_loco_mlp_parallel
#BSUB -o outputs/oracle2_loco_mlp_parallel_%J.out
#BSUB -e outputs/oracle2_loco_mlp_parallel_%J.err
#BSUB -n 9
#BSUB -R "span[hosts=1]"
#BSUB -q hpc
#BSUB -W 02:00
#BSUB -R "rusage[mem=2GB]"
#BSUB -M 2GB

module load python3/3.13.11
source .venv/bin/activate

# Parallelism is across chemistry folds.  Keep numerical libraries single-threaded
# inside each worker to avoid oversubscribing the allocated CPU cores.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p outputs

python3 -u -m project.src.oracle.oracle2.run_loco_parallel \
    project/models/inference_results/mlp_v3/experimental_inference_mlp3_all.csv \
    --output-dir project/models/oracle2/loco_mlp_parallel \
    --max-workers 9
