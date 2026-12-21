#!/bin/bash
# Baseline selections (MODE=select) or fairness-aware retraining (MODE=fair) over regimes.
# Usage: [MODE=select|fair] [OUT=dir] [EXTRA="..."] run_baselines.sh <dataset> <threads> <regimes...>
DS=$1; TH=$2; shift 2
OUT=${OUT:-results/heterogeneity_v2}; MODE=${MODE:-select}
cd "$(dirname "$0")/.."
for R in "$@"; do
  python experiments/baselines.py --mode "$MODE" --dataset "$DS" --regime "$R" --threads "$TH" --out "$OUT" $EXTRA
done
