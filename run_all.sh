#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python3 -I verify_results.py --inputs
mkdir -p results figures logs
while read -r f; do
  echo "Computing $f"
  set -- . results
  case "$f" in make_lead_figures|make_reproducibility_figures|make_new_figures|make_repeated_job_figures|make_revision_figures) set -- results figures .;; make_* ) set -- results figures;; make_figures|matched_pair_decision) set -- .;; esac
  python3 -I "analysis/$f.py" "$@" >"logs/$f.log" 2>&1 || { tail -20 "logs/$f.log"; exit 1; }
done <list
cp archive/abstract_claim_ledger.csv results/
python3 -I analysis/make_abstract_ledger_figure.py results figures
python3 -I verify_results.py
