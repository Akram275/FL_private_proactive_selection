#!/bin/bash
# RQ5 sweep on one dataset: every regime sequentially.
# Usage: run_heterogeneity.sh <dataset> [threads] [regimes...]
DS=${1:-acs:ACSIncome}; TH=${2:-16}; shift 2 2>/dev/null
cd "$(dirname "$0")/.."
if [ $# -gt 0 ]; then REGIMES="$*"
elif [[ "$DS" == acs:* ]]; then
  REGIMES="natural iid label:0.1 label:0.5 label:1 label:5 feature:AGEP:0.5 feature:SEX:0.5 feature:RAC1P:0.5 quantity:1 classes:1 outliers:5:label outliers:5:group:RAC1P:2"
else
  REGIMES="iid label:0.1 label:0.5 label:1 label:5 classes:1 classes:2 quantity:1 outliers:5:label"
fi
for R in $REGIMES; do
  python experiments/heterogeneity.py --dataset "$DS" --regime "$R" --threads "$TH"
done
