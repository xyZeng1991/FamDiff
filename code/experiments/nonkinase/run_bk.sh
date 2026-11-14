#!/bin/bash
# ~/famdiff_nonkinase/run_bk.sh -- 三基线 KDE 重对接，全完写 BK_DONE.txt
cd ~/famdiff_nonkinase
export OBABEL_BIN=~/miniconda3/envs/molop/bin/obabel
pids=()
for m in p2mol flowr diffsbdd; do
  nohup nice -n 10 python3 baseline_kde_dock.py --arm $m --sdf-root baseline_kde_sdf/$m \
    > logs/bk_$m.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
touch BK_DONE.txt
echo "[bk] ALL DONE at $(date)"
