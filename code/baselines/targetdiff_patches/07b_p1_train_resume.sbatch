#!/bin/bash
#SBATCH --job-name=td_resume
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=24:00:00
# Resume TargetDiff training from the latest best-val checkpoint after wall-timeout.
# Usage (env): SEED=2021 RESUME_DIR=<run_dir_with_checkpoints> LEG=2 sbatch 07b_p1_train_resume.sbatch
# Typically submitted with: sbatch --dependency=afterany:<prev_job_id>
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
ENV_TAR=/data/home/$USER/run/envs/targetdiff.tar.gz
TMPENV=/tmp/tdiff_env_$SLURM_JOB_ID
mkdir -p "$TMPENV"
tar -xzf "$ENV_TAR" -C "$TMPENV" 2>&1 | tail -1
set +u; source "$TMPENV/bin/activate"; set -u

TD=/data/home/$USER/run/vendor/targetdiff
DATA=/data/home/$USER/run/data
cd "$TD"
export PYTHONPATH="$TD:${PYTHONPATH:-}"

mkdir -p data
if [ ! -e "data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb" ]; then
  ln -sf "$DATA/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb" \
    "data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb"
fi
if [ ! -e "data/crossdocked_pocket10_pose_split.pt" ]; then
  ln -sf "$DATA/crossdocked_pocket10_pose_split.pt" "data/crossdocked_pocket10_pose_split.pt"
fi

SEED=${SEED:?SEED env required}
RESUME_DIR=${RESUME_DIR:?RESUME_DIR env required (run dir containing checkpoints/)}
LEG=${LEG:-2}
TAG=fgfr2_full_s${SEED}_leg${LEG}

CKPT=$(ls -t "$RESUME_DIR"/checkpoints/*.pt 2>/dev/null | head -1 || true)
if [ -z "$CKPT" ]; then
  echo "=== FATAL: no checkpoint found under $RESUME_DIR/checkpoints ==="
  exit 1
fi
echo "=== resume training seed=$SEED leg=$LEG ckpt=$CKPT ==="
python scripts/train_diffusion.py \
  "$TD/configs/training_fgfr2_full.yml" \
  --logdir ./logs_diffusion_full --tag "$TAG" \
  --seed "$SEED" --resume_ckpt "$CKPT" 2>&1 | tail -60
echo "=== train exit: $? ==="
