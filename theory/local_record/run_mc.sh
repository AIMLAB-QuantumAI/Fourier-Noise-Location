#!/usr/bin/env bash
# Raw Monte Carlo draws behind mc_stats.json (about 150 MB in all), then their statistics.
# Circuit k of a file is drawn with the seed seed0 + k, so the result does not depend on the number of processes.
# Usage (from theory/local_record): bash run_mc.sh [python]
set -e
PY=${1:-python}
mkdir -p mc
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
#                n  D draws seed0 processes output
$PY local_mc.py   16 2 400  2016 8 mc/n16_D2.npz
$PY local_mc.py   64 2 400  2064 8 mc/n64_D2.npz
$PY local_mc.py  256 2 400  2256 8 mc/n256_D2.npz
$PY local_mc.py 1024 2 400  3024 8 mc/n1024_D2.npz
$PY local_mc.py   16 3 400  3016 8 mc/n16_D3.npz
$PY local_mc.py   64 3 400  3064 8 mc/n64_D3.npz
$PY local_mc.py  256 3 400  3256 8 mc/n256_D3.npz
$PY local_mc.py 1024 3 100 51024 4 mc/n1024_D3.npz
$PY local_mc.py   16 4 200 64016 4 mc/n16_D4.npz
$PY mc_stats.py mc/n*_D*.npz
