#!/usr/bin/env bash
# The coverage study of configs/p74_plan.md. The larger testbed's part needs its assembled
# operator and exact designs (stage 1 of configs/p73_plan.md and the designs of stage 2), which
# this script builds first; every stage caches its output under experiments/cache/, so the
# script can be rerun after an interruption.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for kappa in 0.1 0.01; do               # the two diffusivities the larger testbed's part uses
  $PY p73_assemble.py --workers "${WORKERS:-1}" --kappa "$kappa"
  $PY p73_study.py --part designs --kappa "$kappa"
done
$PY p74_coverage.py --part all
$PY p74_scale.py --part all
$PY p74_report.py
