#!/bin/bash
#SBATCH --job-name=flowr_full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=23:00:00
# FLOWR full-data training (FGFR2 project baseline), one seed per job.
# Env: SEED. Data: flowr_crossdock_smol/{train,val,test}.smol
set -uo pipefail
export PATH=/usr/local/cuda/bin:$PATH
source ~/run/miniforge3/etc/profile.d/conda.sh
conda activate flowr

MC=/data/home/$USER/run/vendor/FLOWR
cd "$MC"

SEED=${SEED:?SEED env required}
echo "=== flowr full training seed=$SEED ==="
python -m flowr.train \
    --gpus 1 \
    --seed "$SEED" \
    --use_bucket_sampler \
    --bucket_cost_scale linear \
    --batch_cost 3000 \
    --val_batch_cost 10 \
    --arch pocket \
    --pocket_noise fix \
    --self_condition \
    --max_atoms_pocket 600 \
    --epochs 20 \
    --val_check_epochs 1 \
    --dataset crossdocked \
    --exp_name "fgfr2_full_s${SEED}" \
    --data_path /data/home/$USER/run/data/flowr_crossdock_smol \
    --save_dir /data/home/$USER/run/data/flowr_runs \
    --use_ema \
    --ema_decay 0.999 \
    --lr 5.0e-4 \
    --lr_schedule exponential \
    --lr_gamma 0.998 \
    --use_lig_pocket_rbf \
    --remove_hs \
    --optimal_transport equivariant \
    --categorical_strategy uniform-sample \
    ${EXTRA_ARGS:-} \
    2>&1 | tail -60
echo "=== train exit: $? ==="
