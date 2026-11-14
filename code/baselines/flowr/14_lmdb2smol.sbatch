#!/bin/bash
#SBATCH --job-name=lmdb2smol
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=06:00:00
# Full lmdb -> FLOWR .smol conversion (train/val/test buckets)
set -uo pipefail
source ~/run/miniforge3/etc/profile.d/conda.sh
conda activate flowr
cd ~/run/vendor/FLOWR
python lmdb2smol_full.py 2>&1 | tail -40
echo "=== convert exit: $? ==="
