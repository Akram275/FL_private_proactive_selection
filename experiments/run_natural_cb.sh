#!/bin/bash
# RQ1 on the natural state partition with a class-balanced loss, for the four ACS tasks:
#  - selection baselines (5 releases x 3 trainings), then FairFed / FedFB on the pfl and first 20 random
#    federations of phase0_v2 -> results/baselines_natural_cb
#  - every run of phase0_v2 (all arms, reactive variants included) retrained -> results/phase0_cb
cd "$(dirname "$0")/.." && source ../.venv/bin/activate
ARMS=pfl,pfl_exact,pfl_nohet,random,size_match,top_size,all
i=0
for T in ACSIncome ACSEmployment ACSPublicCoverage ACSTravelTime; do
  D=cuda:$((i % 2)); E=cuda:$(((i + 1) % 2)); i=$((i + 1))
  ( python experiments/baselines.py --dataset acs:$T --regime natural --out results/baselines_natural_cb \
        --release_seeds 5 --train_seeds 3 --threads 4 --device $D --select_device $D --class_weight balanced
    python experiments/baselines.py --mode fair --fair_arms pfl,random --dataset acs:$T --regime natural \
        --source results/phase0_v2/${T}_k5_eps1.0.jsonl --out results/baselines_natural_cb --train_seeds 3 \
        --threads 4 --device $D --class_weight balanced ) > ../logs/bl_natural_cb_$T.log 2>&1 &
  for S in 0 1; do
    [ $S = 0 ] && DEV=$D || DEV=$E
    python experiments/retrain.py --dataset acs:$T --regime natural --fl all --arms $ARMS --shard $S/2 \
        --src_file results/phase0_v2/${T}_k5_eps1.0.jsonl --out_file results/phase0_cb/${T}_k5_eps1.0.jsonl \
        --device $DEV --threads 4 > ../logs/retrain_phase0_${T}_$S.log 2>&1 &
  done
done
wait
echo "natural cb done $(date)"
