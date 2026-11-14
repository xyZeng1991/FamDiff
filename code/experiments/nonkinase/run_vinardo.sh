#!/bin/bash
# ~/famdiff_nonkinase/run_vinardo.sh -- vinardo 稳健性：等非激酶任务收尾 → 3 任务启动
cd ~/famdiff_nonkinase
export OBABEL_BIN=~/miniconda3/envs/molop/bin/obabel
while pgrep -f nonkinase_dock.py > /dev/null; do sleep 300; done
echo "[vinardo] nonkinase clear at $(date)"
ARMC22=./archive/cluster_sync_2026-09-17/data/armC_sel_2022/round1
pids=()
nohup nice -n 10 python3 vinardo_dock.py --arm fd_label --receptor FGFR2 \
  --sdf-root ~/famdiff_ctrl/b1/normal --limit 800 > logs/vinardo_fd_label.log 2>&1 &
pids+=($!)
nohup nice -n 10 python3 vinardo_dock.py --arm armc22 --receptor FGFR2 \
  --sdf-root "$ARMC22" --limit 800 > logs/vinardo_armc22.log 2>&1 &
pids+=($!)
nohup nice -n 10 python3 vinardo_dock.py --arm refdrugs --receptor FGFR2 \
  --sdf-file ~/famdiff_refdrug/refdrugs.sdf > logs/vinardo_refdrugs.log 2>&1 &
pids+=($!)
wait "${pids[@]}"
touch VINARDO_DONE.txt
echo "[vinardo] ALL DONE at $(date)"
