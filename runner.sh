#!/bin/bash
#SBATCH --account=def-npopli_gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=0-01:00
#SBATCH --job-name=lidar_processing
#SBATCH --output=outputs/lidar_%j.out
#SBATCH --error=errors/lidar_%j.err

INPUT_CSV="${1:?need input csv}"
OUTPUT_CSV="${2:?need output csv}"
IDX="${3:-0}"


module --force purge
module load StdEnv/2020
module load gcc/8.4.0


module load python/3.10


# echo "GPU Info:"
# nvidia-smi || true

VENV_DIR="Lidar_venv"   # per-user path avoids rebuilds
if [ ! -d "$VENV_DIR" ]; then
  python -m venv "$VENV_DIR"
  source "$VENV_DIR/bin/activate"
  pip install --upgrade pip
  pip install pandas numpy scipy astropy scikit-learn matplotlib joblib
else
  source "$VENV_DIR/bin/activate"
fi

python - <<'PY'
import sys, numpy, sklearn, matplotlib, pandas
print("Python", sys.version.split()[0])
print("NumPy", numpy.__version__)
print("Pandas", pandas.__version__)
print("sklearn", sklearn.__version__)

PY


echo "Starting chunk ${IDX} → $INPUT_CSV"
TARGET="voxelize_gpu.py"
if [ -f "$TARGET" ]; then
  # remove --cpu to prefer GPU if CuPy works; add --cpu to force CPU
  python "$TARGET" --input "$INPUT_CSV" --output "$OUTPUT_CSV" 
else
  echo "ERROR: $TARGET not found"
  exit 1
fi

#echo "Final GPU mem:"
#nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
