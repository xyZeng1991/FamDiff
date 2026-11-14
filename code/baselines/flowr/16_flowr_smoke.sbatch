#!/bin/bash
#SBATCH --job-name=flowr_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=02:00:00
# FLOWR end-to-end smoke: build mini .smol subset from the full conversion,
# then train 2 epochs on it (validates data loading + model + ckpt loop).
set -uo pipefail
export PATH=/usr/local/cuda/bin:$PATH
source ~/run/miniforge3/etc/profile.d/conda.sh
conda activate flowr

cd ~/run/vendor/FLOWR

echo "=== [1] build mini subset ==="
python - <<'EOF'
import sys
sys.path.insert(0, ".")
from pathlib import Path
from flowr.data.datasets import GeometricDataset
from flowr.util.pocket import PocketComplexBatch

src = Path("/data/home/$USER/run/data/flowr_crossdock_smol")
dst = Path("/data/home/$USER/run/data/flowr_smoke_smol")
dst.mkdir(parents=True, exist_ok=True)
for name, n in [("train", 2000), ("val", 50), ("test", 50)]:
    ds = GeometricDataset.load(src / f"{name}.smol", dataset="crossdocked")
    objs = list(ds._data)[:n] if hasattr(ds._data, "__getitem__") else ds._data.to_list()[:n]
    batch = PocketComplexBatch.from_list(objs)
    out = dst / f"{name}.smol"
    out.write_bytes(batch.to_bytes())
    print(f"mini {name}: {len(objs)} -> {out}")
EOF
echo "=== [2] mini training (2 epochs) ==="
python -m flowr.train \
    --gpus 1 \
    --seed 2021 \
    --use_bucket_sampler \
    --bucket_cost_scale linear \
    --batch_cost 3000 \
    --val_batch_cost 10 \
    --arch pocket \
    --pocket_noise fix \
    --self_condition \
    --max_atoms_pocket 600 \
    --epochs 2 \
    --val_check_epochs 1 \
    --dataset crossdocked \
    --exp_name fgfr2_smoke \
    --data_path /data/home/$USER/run/data/flowr_smoke_smol \
    --save_dir /data/home/$USER/run/data/flowr_runs_smoke \
    --use_ema \
    --ema_decay 0.999 \
    --lr 5.0e-4 \
    --lr_schedule exponential \
    --lr_gamma 0.998 \
    --use_lig_pocket_rbf \
    --remove_hs \
    --optimal_transport equivariant \
    --categorical_strategy uniform-sample \
    2>&1 | tail -50
echo "=== smoke exit: $? ==="
