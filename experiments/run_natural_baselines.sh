#!/bin/bash
# RQ1 baselines on the natural state partition, after phase0_v2 is complete.
# Baseline selections (protocol of phase0: 5 releases, 3 trainings) -> results/baselines_natural,
# then FairFed / FedFB on the pfl and first 20 random federations of phase0_v2.
cd "$(dirname "$0")/.."
while pgrep -f "experiments/phase0.py" > /dev/null; do sleep 120; done
for T in ACSIncome ACSEmployment ACSPublicCoverage ACSTravelTime; do
  python experiments/baselines.py --dataset acs:$T --regime natural --out results/baselines_natural \
      --release_seeds 5 --train_seeds 3 --threads 10 > ../logs/bl_natural_$T.log 2>&1 &
done
wait
for T in ACSIncome ACSEmployment ACSPublicCoverage ACSTravelTime; do
  python experiments/baselines.py --mode fair --fair_arms pfl,random --dataset acs:$T --regime natural \
      --source results/phase0_v2/${T}_k5_eps1.0.jsonl --out results/baselines_natural --train_seeds 3 \
      --threads 10 > ../logs/fair_natural_$T.log 2>&1 &
done
wait
