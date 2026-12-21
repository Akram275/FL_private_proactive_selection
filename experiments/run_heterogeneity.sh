#!/bin/bash
# RQ5 sweep on one dataset: every regime sequentially.
# Usage: run_heterogeneity.sh <dataset> [threads] [regimes...]
DS=${1:-acs:ACSIncome}; TH=${2:-16}; shift 2 2>/dev/null
OUT=${OUT:-results/heterogeneity}
ONLY=${ONLY:+--only $ONLY}   # e.g. ONLY=het,rep runs the term ablations of the final objective
cd "$(dirname "$0")/.."
if [ $# -gt 0 ]; then REGIMES="$*"
elif [[ "$DS" == acs:* ]]; then
  REGIMES="label:0.1 label:0.5 label:1 label:5 outliers:5:label outliers:5:group:RAC1P:2 classes:1 quantity:1 natural iid feature:AGEP:0.5 feature:SEX:0.5 feature:RAC1P:0.5"
else
  REGIMES="label:0.1 label:0.5 label:1 label:5 classes:2 classes:1 outliers:5:label quantity:1 iid"
fi
for R in $REGIMES; do
  export FEDSEL_DEVICE=${FEDSEL_DEVICE:-cuda}
  python experiments/heterogeneity.py --dataset "$DS" --regime "$R" --threads "$TH" --out "$OUT" $ONLY
done
