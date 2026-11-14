#!/bin/bash
#SBATCH --job-name=ds_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=01:30:00
# DiffSBDD end-to-end smoke: 1 epoch on lmdb-converted npz data.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$PATH
source ~/run/miniforge3/etc/profile.d/conda.sh
conda activate diffsbdd

DS=/data/home/$USER/run/vendor/DiffSBDD
cd "$DS"

python train.py \
  --config /data/home/$USER/run/fgfr2/deploy/slurm/crossdock_fgfr2_smoke.yml \
  2>&1 | tail -50
echo "=== smoke exit: $? ==="
