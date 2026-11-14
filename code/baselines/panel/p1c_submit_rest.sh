#!/bin/bash
# p1c_submit_rest.sh -- background watcher: submit the 5 remaining P1c panel
# jobs that hit AssocMaxSubmitJobLimit, retrying every 10 min. Idempotent:
# skips tags already recorded in submitted_jobs.txt. Exits when all 5 done.
# Launch: setsid nohup bash p1c_submit_rest.sh > submit_rest.log 2>&1 &
RUN=/data/home/$USER/run
OUT=$RUN/data/baseline_sel
LOG=$OUT/submitted_jobs.txt
SL=$RUN/deploy/slurm
PREP=$(awk '$2=="prep"{print $1}' "$LOG")

DSB_NOTE="local_staging_20260905_tgz"
MC_NOTE="G2_generated.pt_last.ckpt_epoch14_100pk_steps100_refatoms"

have() { grep -qw "$1" "$LOG"; }

try_sub() {  # try_sub <tag> <args...> -> 0 if submitted or already have
  local tag="$1"; shift
  have "$tag" && return 0
  local out id
  out=$(sbatch "$@" 2>&1) || { echo "[$(date +%H:%M)] $tag pend: $(echo "$out" | head -1)"; return 1; }
  id=$(echo "$out" | grep -o '[0-9]\+')
  [ -z "$id" ] && return 1
  sleep 6
  if [ -n "$(squeue -h -j "$id")" ] || [ -n "$(sacct -j "$id" --format=JobID -n)" ]; then
    echo "$id $tag" >> "$LOG"
    echo "[$(date +%H:%M)] $tag OK job=$id"
    return 0
  fi
  echo "[$(date +%H:%M)] $tag GHOST job=$id -- NOT resubmitting, manual check needed"
  return 1
}

while true; do
  try_sub molcraft_s2022 --dependency=afterok:$PREP --job-name=p1c_mc \
    "--export=ALL,BS_MODEL=molcraft,BS_SEED=s2022,BS_ROOT=$OUT/mc_src,BS_GLOB=s2022/*.sdf,BS_SOURCE_NOTE=$MC_NOTE" \
    $SL/p1c_panel.sbatch
  try_sub diffsbdd_s2023 --dependency=afterok:$PREP --job-name=p1c_dsb \
    "--export=ALL,BS_MODEL=diffsbdd,BS_SEED=s2023,BS_ROOT=$OUT/diffsbdd_src,BS_GLOB=s2023/*.sdf,BS_SOURCE_NOTE=$DSB_NOTE" \
    $SL/p1c_panel.sbatch
  try_sub flowr_s2023 --dependency=afterok:$PREP --job-name=p1c_flr \
    "--export=ALL,BS_MODEL=flowr,BS_SEED=s2023,BS_ROOT=$RUN/data/flowr_gen,BS_GLOB=s2023/sdf/*.sdf,BS_SOURCE_NOTE=cluster_flowr_gen" \
    $SL/p1c_panel.sbatch
  try_sub p2mol_s2023 --dependency=afterok:$PREP --job-name=p1c_p2m \
    "--export=ALL,BS_MODEL=p2mol,BS_SEED=s2023,BS_ROOT=$RUN/data/p2mol_gen,BS_GLOB=s2023/id_*/sample_*/SDF/*.sdf,BS_SOURCE_NOTE=cluster_p2mol_gen,BS_POCKET_REGEX=id_(\d+)/" \
    $SL/p1c_panel.sbatch
  try_sub molcraft_s2023 --dependency=afterok:$PREP --job-name=p1c_mc \
    "--export=ALL,BS_MODEL=molcraft,BS_SEED=s2023,BS_ROOT=$OUT/mc_src,BS_GLOB=s2023/*.sdf,BS_SOURCE_NOTE=$MC_NOTE" \
    $SL/p1c_panel.sbatch
  n=$(grep -c -e molcraft_s2022 -e s2023 "$LOG")
  [ "$n" -ge 5 ] && { echo "ALL_REMAINING_SUBMITTED $(date)"; break; }
  sleep 600
done
