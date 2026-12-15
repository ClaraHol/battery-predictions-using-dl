#!/bin/bash
#BSUB -J pca_knn_lifetime
#BSUB -q hpc
#BSUB -n 1
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 04:00
#BSUB -o outputs/pca_knn_lifetime_%J.out
#BSUB -e outputs/pca_knn_lifetime_%J.err

set -euo pipefail

source .venv/bin/activate

mkdir -p outputs project/src/inference_analysis/pca_knn_lifetime

python project/src/inference_analysis/analyze_pca_knn_lifetime.py \
  --pca project/models/inference_results/pca_v1/experimental_inference_pca14_all.csv \
  --pca-model project/models/inference_results/pca_v1/encoded_observation_pca14.npz \
  --output-dir project/src/inference_analysis/pca_knn_lifetime \
  --max-neighbors 10 \
  --k-values 1 3 5 \
  --permutations 2000 \
  --distance-metrics euclidean whitened
