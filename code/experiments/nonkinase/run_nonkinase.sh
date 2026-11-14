#!/bin/bash
# ~/famdiff_nonkinase/run_nonkinase.sh -- 受体制备 → 等重对接收尾 → 6 组合启动
cd ~/famdiff_nonkinase
mkdir -p logs results tmp
export OBABEL_BIN=~/miniconda3/envs/molop/bin/obabel

# 1) 受体（幂等）
python3 prep_receptors.py >> run.log 2>&1 || { echo "[run] receptor prep FAILED" >> run.log; exit 1; }

# 2) armC SDF 根定位（find 兜底；找不到的种子自动降级跳过）
declare -A ARMC
for seed in 2022 2023; do
  p=""
  for base in ../../../data/gen_archive ../../../data/ctrl; do
    [ -z "$p" ] && [ -d "$base/armC_sel_$seed" ] && p="$base/armC_sel_$seed"
  done
  [ -z "$p" ] && p=$(find ../../../data -maxdepth 3 -type d -name "armC_sel_$seed" 2>/dev/null | head -1)
  ARMC[$seed]="$p"
  echo "[run] armC_sel_$seed -> ${ARMC[$seed]:-NOT FOUND}" >> run.log
done

# 3) 等 ex=4 重对接链跑完（不抢它的 CPU；链已完成则立即通过）
while pgrep -f dock_redock.py > /dev/null; do sleep 300; done
echo "[run] redock clear at $(date)" >> run.log

# 4) 启动：fd_label + armC × {1BTY, 1EVE}
pids=()
launch () {  # arm rec root
  nohup nice -n 10 python3 nonkinase_dock.py --arm "$1" --receptor "$2" --sdf-root "$3" \
    > "logs/$1_$2.log" 2>&1 &
  pids+=($!)
}
launch fd_label 1BTY ~/famdiff_ctrl/b1/normal
launch fd_label 1EVE ~/famdiff_ctrl/b1/normal
[ -n "${ARMC[2022]}" ] && launch armc22 1BTY "${ARMC[2022]}/round1"
[ -n "${ARMC[2022]}" ] && launch armc22 1EVE "${ARMC[2022]}/round1"
[ -n "${ARMC[2023]}" ] && launch armc23 1BTY "${ARMC[2023]}/round1"
[ -n "${ARMC[2023]}" ] && launch armc23 1EVE "${ARMC[2023]}/round1"
echo "[run] launched ${#pids[@]} jobs at $(date)" >> run.log
wait "${pids[@]}"
echo "[run] ALL NONKINASE DONE at $(date)" >> run.log
touch DONE.txt
