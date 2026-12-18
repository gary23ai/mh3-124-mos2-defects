#!/usr/bin/env bash
set -euo pipefail
DATA="$(cd "${1:?Pass the extracted data directory}" && pwd)"
cd "$(dirname "$0")"
if [ -e results ]; then echo "Use a fresh copy to avoid mixing outputs." >&2; exit 2; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p results/figures
python -B src/fullnull.py --data "$DATA" --out results --n-proc 2 --figures
python -B src/fullnull.py --data "$DATA" --out results/retrace --n-proc 2 --retrace-poses
python -B src/fullnull.py --data "$DATA" --out results/scale4 --null-sigmas 4 --n-null-rand 200 --n-proc 2
python -B check.py results
