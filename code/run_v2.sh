#!/bin/bash
# Version 2 runs: 180-day-window monthly retraining (all settings) and partial feedback.
# The existing seven detectors are not rerun under full feedback; their results are unchanged.
cd "$(dirname "$0")"
set -e
for N in 1 2 3 4 5; do
  echo "=== window main seed $N $(date +%T)"
  python3 -I evaluate.py $N --models MLR180 --tag mainw > ../results/eval_mainw_$N.log 2>&1
done
for N in 1 2 3; do
  echo "=== window sensitivity seed $N $(date +%T)"
  python3 -I evaluate.py $N --models MLR180 --tag b005w --budget 0.005 > ../results/eval_b005w_$N.log 2>&1
  python3 -I evaluate.py $N --models MLR180 --tag b02w --budget 0.02 > ../results/eval_b02w_$N.log 2>&1
  python3 -I evaluate.py $N --models MLR180 --tag d60w --delay 60 > ../results/eval_d60w_$N.log 2>&1
done
for N in 1 2 3; do
  echo "=== partial feedback seed $N $(date +%T)"
  python3 -I evaluate.py $N --models RU,IF,SLR,MLR,MLR180,OLR,OLA,ARF --feedback partial --discover 0.2 --discover-delay 60 --tag pf > ../results/eval_pf_$N.log 2>&1
done
echo "=== all done $(date +%T)"
