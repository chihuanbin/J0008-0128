#!/usr/bin/env bash
# Run inside an extracted working copy. Existing generated tables and plots will be regenerated.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NPROC="${NPROC:-5}"
unset USE_AGIS
mkdir -p figures results
python3 get_gaia.py --local --directory data
python3 data/fetch_rvs.py
python3 make_flat.py
python3 verify_nss.py
python3 analysis.py
python3 mass.py
python3 audit.py
python3 grid.py
python3 check_grid.py
python3 clock.py
python3 forecast.py
python3 check_numerics.py results/numerical_check.json
python3 plot.py
python3 verify_results.py
