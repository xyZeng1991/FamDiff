#!/bin/bash
# p1c_submit.sh -- submit P1c prep + 12 panel jobs with afterok dependency.
# Submit protocol: 5 retries + squeue ghost check.
RUN=/data/home/$USER/run
OUT=$RUN/data/baseline_sel
LOG=$OUT/submitted_jobs.txt
: > "$LOG"
BASE_N=$(squeue -h -u $USER | wc -l)

sub() {  # sub <retry-tag> <sbatch args...>
  local tag="$1"; shift
  local id="" i
  for i in 1 2 3 4 5; do
    id=$(sbatch "$@" 2>&1)
    case "$id" in
      *ubmitted*) id=$(echo "$id" | grep -o '[0-9]\+'); break ;;
      *) echo "[$tag] try$i FAIL: $id"; sleep 12; id="" ;;
    esac
  done
  if [ -z "$id" ]; then echo "[$tag] SUBMIT_FAILED_ALL_RETRIES"; return 1; fi
  sleep 8
  if [ -n "$(squeue -h -j "$id")" ]; then
    echo "$id $tag" >> "$LOG"; echo "[$tag] OK job=$id"
  elif [ -n "$(sacct -j "$id" --format=JobID -n)" ]; then
    echo "$id $tag" >> "$LOG"; echo "[$tag] OK(fast-pass) job=$id"
  else
    echo "[$tag] GHOST? job=$id NOT in squeue/sacct -- investigate before resubmit"
    return 1
  fi
}

sub prep --job-name=p1c_prep $RUN/deploy/slurm/p1c_prep.sbatch || exit 1
PREP=$(awk '$2=="prep"{print $1}' "$LOG")
echo "PREP=$PREP"

DSB_NOTE="local_staging_20260905_tgz"
MC_NOTE="G2_generated.pt_last.ckpt_epoch14_100pk_steps100_refatoms"

for SEED in s2021 s2022 s2023; do
  sub diffsbdd_$SEED --dependency=afterok:$PREP --job-name=p1c_dsb \
    "--export=ALL,BS_MODEL=diffsbdd,BS_SEED=$SEED,BS_ROOT=$OUT/diffsbdd_src,BS_GLOB=$SEED/*.sdf,BS_SOURCE_NOTE=$DSB_NOTE" \
    $RUN/deploy/slurm/p1c_panel.sbatch
  sub flowr_$SEED --dependency=afterok:$PREP --job-name=p1c_flr \
    "--export=ALL,BS_MODEL=flowr,BS_SEED=$SEED,BS_ROOT=$RUN/data/flowr_gen,BS_GLOB=$SEED/sdf/*.sdf,BS_SOURCE_NOTE=cluster_flowr_gen" \
    $RUN/deploy/slurm/p1c_panel.sbatch
  sub p2mol_$SEED --dependency=afterok:$PREP --job-name=p1c_p2m \
    "--export=ALL,BS_MODEL=p2mol,BS_SEED=$SEED,BS_ROOT=$RUN/data/p2mol_gen,BS_GLOB=$SEED/id_*/sample_*/SDF/*.sdf,BS_SOURCE_NOTE=cluster_p2mol_gen,BS_POCKET_REGEX=id_(\d+)/" \
    $RUN/deploy/slurm/p1c_panel.sbatch
  sub molcraft_$SEED --dependency=afterok:$PREP --job-name=p1c_mc \
    "--export=ALL,BS_MODEL=molcraft,BS_SEED=$SEED,BS_ROOT=$OUT/mc_src,BS_GLOB=$SEED/*.sdf,BS_SOURCE_NOTE=$MC_NOTE" \
    $RUN/deploy/slurm/p1c_panel.sbatch
done

echo "=== SUBMIT_SUMMARY base=$BASE_N now=$(squeue -h -u $USER | wc -l) ==="
cat "$LOG"
