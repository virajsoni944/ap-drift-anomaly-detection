#!/bin/bash
# Seeds 1-5: build stream, main evaluation; seeds 1-3 also get the sensitivity runs.
cd "$(dirname "$0")"
for N in 1 2 3 4 5; do
  echo "=== seed $N build $(date +%T)"
  python3 -I stream.py $N > ../data/build$N.log 2>&1 || { echo "build $N failed"; exit 1; }
  echo "=== seed $N main $(date +%T)"
  python3 -I evaluate.py $N --tag main > ../results/eval_main$N.log 2>&1 || { echo "eval $N failed"; exit 1; }
  if [ $N -le 3 ]; then
    python3 -I evaluate.py $N --tag b005 --budget 0.005 > ../results/eval_b005_$N.log 2>&1
    python3 -I evaluate.py $N --tag b02 --budget 0.02 > ../results/eval_b02_$N.log 2>&1
    python3 -I evaluate.py $N --tag d60 --delay 60 > ../results/eval_d60_$N.log 2>&1
  fi
done
echo "=== all done $(date +%T)"
