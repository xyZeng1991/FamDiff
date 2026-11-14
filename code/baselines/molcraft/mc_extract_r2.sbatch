#!/bin/bash
#SBATCH --job-name=mc_extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=2:00:00
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
# mc_extract_r2.sbatch -- P1c recovery: MolCRAFT generated.pt extraction on compute node
# (login node 5-min killer makes full 3-seed extraction infeasible; RDLogger typo fixed)
set -o pipefail
export HOME=/data/home/$USER
source /data/home/$USER/run/miniforge3/etc/profile.d/conda.sh
conda activate molcraft
export WANDB_MODE=disabled
cd /data/home/$USER/run
python deploy/mc_pt_extract.py
RC=$?
echo "=== MC_EXTRACT_R2_RC $RC $(date) ==="
for s in s2021 s2022 s2023; do echo "$s: $(ls data/baseline_sel/mc_src/$s/*.sdf 2>/dev/null | wc -l)"; done
exit $RC
