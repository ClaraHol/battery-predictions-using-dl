#!/bin/bash
#BSUB -J cv_validation_env_compare
#BSUB -q hpc
#BSUB -n 1
#BSUB -W 01:00
#BSUB -R "rusage[mem=2GB]"
#BSUB -o outputs/cv_validation_env_compare_%J.out
#BSUB -e outputs/cv_validation_env_compare_%J.err

set -euo pipefail

# ----------------------------------------------------------------------
# Run the 5-fold CV propagation diagnostic in:
#   1) the existing newer environment: .venv
#   2) the reproduction environment: .venv_reproduction
# Then compare the two outputs.
#
# Submit from repository root:
#
#   mkdir -p outputs
#   bsub < src/reproduction/run_cv_validation_both_envs.sh
#
# Or run interactively:
#
#   bash src/reproduction/run_cv_validation_both_envs.sh
# ----------------------------------------------------------------------

REPO_ROOT="$(pwd)"
REPRO_DIR="${REPO_ROOT}/project/src/reproduction"
SCRIPT="${REPRO_DIR}/diagnose_cv_validation_propagation.py"

OUTPUT_ROOT="${REPRO_DIR}/outputs/cv_validation_env_compare"
NEWER_OUT="${OUTPUT_ROOT}/newer"
REPRO_OUT="${OUTPUT_ROOT}/reproduction"
COMPARE_OUT="${OUTPUT_ROOT}/comparison_native"

mkdir -p "${NEWER_OUT}" "${REPRO_OUT}" "${COMPARE_OUT}" outputs

# Avoid numerical-library oversubscription.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

if [ ! -f "${SCRIPT}" ]; then
    echo "ERROR: diagnostic script not found:"
    echo "  ${SCRIPT}"
    exit 1
fi

# Locate newer venv.
if [ -f "${REPO_ROOT}/.venv/bin/activate" ]; then
    NEWER_VENV="${REPO_ROOT}/.venv"
elif [ -f "${REPRO_DIR}/.venv/bin/activate" ]; then
    NEWER_VENV="${REPRO_DIR}/.venv"
else
    echo "ERROR: could not find newer environment .venv"
    exit 1
fi

# Locate reproduction venv.
if [ -f "${REPO_ROOT}/.venv_reproduction/bin/activate" ]; then
    REPRO_VENV="${REPO_ROOT}/.venv_reproduction"
elif [ -f "${REPRO_DIR}/.venv_reproduction/bin/activate" ]; then
    REPRO_VENV="${REPRO_DIR}/.venv_reproduction"
else
    echo "ERROR: could not find reproduction environment .venv_reproduction"
    exit 1
fi


echo "============================================================"
echo "1/3 NEWER ENVIRONMENT"
echo "============================================================"

# Do NOT load python3/3.12.15; that DTU module is unavailable.
# Activate the already-created newer venv directly.
module purge || true
source "${NEWER_VENV}/bin/activate"

echo "VIRTUAL_ENV=${VIRTUAL_ENV}"
echo "python=$(which python)"
python --version
python - <<'PY'
import numpy, scipy, sklearn
print("numpy       :", numpy.__version__)
print("scipy       :", scipy.__version__)
print("scikit-learn:", sklearn.__version__)
try:
    import optuna
    print("optuna      :", optuna.__version__)
except Exception as e:
    print("optuna import failed:", e)
PY

cd "${REPRO_DIR}"

python -u diagnose_cv_validation_propagation.py run \
    --label newer \
    --output-dir "${NEWER_OUT}" \
    --ordering native \
    --config both

deactivate


echo
echo "============================================================"
echo "2/3 REPRODUCTION ENVIRONMENT"
echo "============================================================"

module purge || true
module load python3/3.9.19
source "${REPRO_VENV}/bin/activate"

echo "VIRTUAL_ENV=${VIRTUAL_ENV}"
echo "python=$(which python)"
python --version
python - <<'PY'
import numpy, scipy, sklearn
print("numpy       :", numpy.__version__)
print("scipy       :", scipy.__version__)
print("scikit-learn:", sklearn.__version__)
try:
    import optuna
    print("optuna      :", optuna.__version__)
except Exception as e:
    print("optuna import failed:", e)
PY

cd "${REPRO_DIR}"

python -u diagnose_cv_validation_propagation.py run \
    --label reproduction \
    --output-dir "${REPRO_OUT}" \
    --ordering native \
    --config both

deactivate


echo
echo "============================================================"
echo "3/3 COMPARE ENVIRONMENTS"
echo "============================================================"

module purge || true
module load python3/3.9.19
source "${REPRO_VENV}/bin/activate"

cd "${REPRO_DIR}"

python -u diagnose_cv_validation_propagation.py compare \
    --a-dir "${NEWER_OUT}" \
    --b-dir "${REPRO_OUT}" \
    --a-label newer \
    --b-label reproduction \
    --output-dir "${COMPARE_OUT}"

deactivate


echo
echo "============================================================"
echo "DONE"
echo "============================================================"
echo "Newer outputs:"
echo "  ${NEWER_OUT}"
echo "Reproduction outputs:"
echo "  ${REPRO_OUT}"
echo "Comparison outputs:"
echo "  ${COMPARE_OUT}"
