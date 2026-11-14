#!/bin/bash
#SBATCH --job-name=npz_conv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=08:00:00
# TargetDiff lmdb -> DiffSBDD npz 全量转换（CPU 密集，捎带 1 卡与队内其他作业口径一致）。
# 环境激活：优先 conda-pack 解包模式（~/run/envs/*.tar.gz，见 02b_pack.sbatch/04_pockets.sbatch）；
# diffsbdd 是 08_env_build_diffsbdd.sh 就地构建的原生 env，无 tarball 时回退
# conda activate（与 11_diffsbdd_extract.sbatch / 12_molcraft_train.sbatch 同款）。
set -uo pipefail

REPO=/data/home/$USER/run/fgfr2
DATA=/data/home/$USER/run/data
LMDB=$DATA/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb
OUTDIR=$DATA/diffsbdd_processed_from_lmdb
SPLIT=$DATA/crossdocked_pocket10_pose_split.pt

ENV_TAR=$HOME/run/envs/diffsbdd.tar.gz
RT_DIR="${TMPDIR:-$HOME/run/envs/rt_ds}"
if [ -f "$ENV_TAR" ]; then
  echo "conda-pack 解包激活: $ENV_TAR"
  mkdir -p "$RT_DIR"
  tar -xzf "$ENV_TAR" -C "$RT_DIR"
  set +u; source "$RT_DIR/bin/activate"; set -u
else
  source ~/run/miniforge3/etc/profile.d/conda.sh
  conda activate diffsbdd
fi

[ -f "$LMDB" ] || { echo "FATAL: 缺 lmdb: $LMDB"; exit 1; }
mkdir -p "$OUTDIR"

SPLIT_ARG=""
if [ -f "$SPLIT" ]; then
  SPLIT_ARG="--split $SPLIT"
else
  echo "[warn] 无 split 文件 ($SPLIT)，全量进 train.npz + 自动抽 val"
fi

echo "=== lmdb -> npz 转换开始 $(date) ==="
python "$REPO/deploy/npz_for_diffsbdd.py" \
  --lmdb "$LMDB" \
  --out-dir "$OUTDIR" \
  $SPLIT_ARG \
  2>&1 | tail -60
echo "=== convert exit: $? ==="

ls -lh "$OUTDIR" 2>/dev/null | head -15
echo "=== JOB_DONE ==="
