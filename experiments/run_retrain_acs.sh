#!/bin/bash
# Retrain every ACSIncome federation of results/heterogeneity_v2 with a class-balanced loss (experiments/retrain.py).
# Passes repeat while selection or ablation runs on ACSIncome still append to the source files, then one last pass.
# usage: run_retrain_acs.sh <device> [reverse]
cd "$(dirname "$0")/.." && source ../.venv/bin/activate
DEV=$1
REGS="label:0.1 label:0.5 label:1 label:5 iid feature:SEX:0.5 quantity:1 outliers:5:label outliers:5:group:RAC1P:2 classes:1"
[ "$2" = reverse ] && REGS=$(echo $REGS | tr ' ' '\n' | tac | tr '\n' ' ')
while true; do
  busy=$(pgrep -f "(heterogeneity|baselines).py .*--dataset acs:ACSIncome")
  for R in $REGS; do
    python experiments/retrain.py --dataset acs:ACSIncome --regime $R --device $DEV --threads 4
  done
  [ -z "$busy" ] && break
  sleep 300
done
echo "retrain on $DEV done $(date)"
