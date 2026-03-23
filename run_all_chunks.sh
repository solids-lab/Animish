#!/usr/bin/env bash
set -euo pipefail

CHUNK_DIR="${1:-chunks}"
OUT_DIR="${2:-outputs_chunks}"
SCRIPT="runner.sh"   # updated slurm file name below

mkdir -p "$OUT_DIR"

i=0
for f in "$CHUNK_DIR"/part_*.csv; do
  base=$(basename "$f" .csv)
  out_csv="$OUT_DIR/${base}_voxelized.csv"
  sbatch "$SCRIPT" "$f" "$out_csv" "$i"
  i=$((i+1))
done
