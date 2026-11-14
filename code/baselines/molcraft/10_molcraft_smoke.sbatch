#!/bin/bash
#SBATCH --job-name=mc_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=02:00:00
# MolCRAFT GPU smoke on FGFR2 config: --debug (800-sample subset), 1 epoch, incl. one validation cycle.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$PATH
source ~/run/miniforge3/etc/profile.d/conda.sh
conda activate molcraft
export WANDB_MODE=disabled

MC=/data/home/$USER/run/vendor/MolCRAFT/MolCRAFT
cd "$MC"

python train_bfn.py \
  --config_file configs/fgfr2_full.yaml \
  --exp_name fgfr2_smoke --revision s2021 \
  --debug --no_wandb --seed 2021 \
  --batch_size 8 --epochs 1 \
  2>&1 | tail -80
echo "=== smoke exit: $? ==="
