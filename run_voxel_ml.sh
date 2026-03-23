#!/bin/bash
#SBATCH --account=def-npopli_gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0-06:00
#SBATCH --job-name=voxel_ml
#SBATCH --output=voxel_ml_%j.out
#SBATCH --error=voxel_ml_%j.err

set -euo pipefail

# ---- Modules: no CUDA needed for sklearn ----
module --force purge
module load StdEnv/2020
module load python/3.10

# ---- Thread pinning: prevents oversubscription + reduces noise ----
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export VECLIB_MAXIMUM_THREADS="${SLURM_CPUS_PER_TASK}"

# Optional: keep only non-actionable warning classes quiet
export PYTHONWARNINGS="ignore::FutureWarning,ignore::DeprecationWarning"

echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}"
echo "Running on node(s): ${SLURM_NODELIST}"

# ---- Per-job venv in SLURM_TMPDIR (fast local disk) ----
VENV_DIR="${SLURM_TMPDIR:-$PWD}/voxel_ml_venv"
python -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip wheel setuptools
python -m pip install --no-cache-dir pandas numpy scipy scikit-learn matplotlib joblib xgboost


# Sanity print
python - <<'PY'
import sys, numpy, sklearn, matplotlib, pandas
print("Python", sys.version.split()[0])
print("NumPy", numpy.__version__)
print("Pandas", pandas.__version__)
print("sklearn", sklearn.__version__)
print("Matplotlib", matplotlib.__version__)
PY

# ---- Run pipeline ----
PY_SCRIPT="voxel_ml.py"
CSV_IN="filetracker_poisoned_voxelized.csv"
OUT_HTML="report_voxel_ml.html"

# Format: YYYY-MM-DD_HH-MM-SS (colons in time should be fine on Linux)
timestamp=$(date +"%Y-%m-%d_%H-%M-%S") 
new_filename="${OUT_HTML%.*}_${timestamp}"



[[ -f "$PY_SCRIPT" ]] || { echo "ERROR: $PY_SCRIPT not found"; exit 1; }
[[ -f "$CSV_IN" ]] || { echo "ERROR: $CSV_IN not found"; exit 1; }

python "$PY_SCRIPT" \
  --csv "$CSV_IN" \
  --voxel-col "voxel" \
  --label-col "class(Benign=0/Malignant=1)" \
  --max-rows 9286 \
  --dim-keep 30 \
  --n-splits 5 \
  --test-size 0.25 \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --report "$new_filename"

echo "Done. Report: $new_filename"
realpath "$new_filename" || true
