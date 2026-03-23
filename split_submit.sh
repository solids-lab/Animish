#!/bin/bash
#SBATCH --account=def-npopli_gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0-00:05
#SBATCH --job-name=split_csv
#SBATCH --output=outputs/split_%j.out
#SBATCH --error=errors/split_%j.err


module --force purge
module load StdEnv/2020
module load python/3.10

echo "Running on $(hostname)"
echo "Python version:"
python --version
VENV_DIR="Lidar_venv"
if [ ! -d "$VENV_DIR" ]; then
  python -m venv "$VENV_DIR"
  source "$VENV_DIR/bin/activate"
  pip install --upgrade pip
  pip install pandas numpy scipy astropy scikit-learn matplotlib joblib
else
  source "$VENV_DIR/bin/activate"
fi

echo "Splitting CSV..."
python split_csv.py \
  --input filetracker_poisoned_injected.csv \
  --outdir chunks \
  --num_chunks 100

echo "Done."
