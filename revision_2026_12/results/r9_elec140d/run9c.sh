#!/bin/bash
# change-target Electricity runs: 4 workers, mkdir locks so no job runs twice
cd /home/user/campaign/code/lt_faithful
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
worker() { while read m s; do
  [ -f results/elec140d/${m}_ep16_wu575_s$s/summary.json ] && continue
  mkdir logs/r3/locks9/${m}_$s 2>/dev/null || continue
  python3 run_faithful.py --ds elec140d --model $m --seed $s --epochs 16 --warmup 575 > logs/r3/elec140d_${m}_s$s.log 2>&1
done < logs/r3/jobs6.txt; }
worker & worker &
wait
for s in 0 100 200 300 400; do [ -f results/elec140d/Static-MLP-x_s$s/summary.json ] || python3 ogd.py --ds elec140d --seed $s --lags 0 > logs/r3/elec140d_ogd_s$s.log 2>&1; done
echo ALLDONE > logs/r3/done9.flag
