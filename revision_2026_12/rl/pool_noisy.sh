#!/bin/bash
# noisy CartPole: observation noise std 0.3 (scaled units) and 30% dropped frames, in training and evaluation
cd /home/user/r3/lt/rl; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
worker() { while read m s; do
  [ -f runs/CartPole-P-n0.3-d0.3_${m}_s$s/summary.json ] && continue
  mkdir locks_noisy/${m}_$s 2>/dev/null || continue
  python3 lt_rl.py --task CartPole-P --mem $m --seed $s --steps 500000 --train_noise 0.3 --train_drop 0.3 > logs/noisy_${m}_$s.log 2>&1
done < jobs_noisy.txt; }
worker & worker &
wait
