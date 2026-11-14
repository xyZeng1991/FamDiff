#!/bin/bash
#SBATCH --job-name=mc_full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=23:00:00
# MolCRAFT full-data G2-baseline training (FGFR2 project), one seed per job.
# Env: SEED (2021/2022/2023). Resume: add --resume flag arg if recovering.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$PATH
source ~/run/miniforge3/etc/profile.d/conda.sh
conda activate molcraft
export WANDB_MODE=disabled

MC=/data/home/$USER/run/vendor/MolCRAFT/MolCRAFT
cd "$MC"

SEED=${SEED:?SEED env required}
echo "=== molcraft full training seed=$SEED ==="
python train_bfn.py \
  --config_file configs/fgfr2_full.yaml \
  --exp_name fgfr2_full --revision "s${SEED}" \
  --no_wandb --seed "$SEED" \
  --batch_size 8 --epochs 15 \
  ${EXTRA_ARGS:-} \
  2>&1 | tail -80
echo "=== train exit: $? ==="
