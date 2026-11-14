#!/bin/bash
#SBATCH --job-name=ds_extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=08:00:00
# Job A: extract downsampled CrossDocked tarball + build a MINI processed npz set
# (300/20/20) with DiffSBDD's own process_crossdock.py, for GPU smoke runs.
# The FULL processing job is submitted separately after extraction completes.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$PATH
source ~/run/miniforge3/etc/profile.d/conda.sh
conda activate diffsbdd

DATA=/data/home/$USER/run/data
TGZ=$DATA/downsampled_CrossDocked2020_v1.3.tgz
BASEDIR=$DATA/diffsbdd_base

echo "=== [1] extract tarball ==="
mkdir -p "$BASEDIR"
cd "$BASEDIR"
if [ ! -d crossdocked_pocket10 ]; then
  tar -xzf "$TGZ" -C "$BASEDIR" && echo EXTRACT_OK || { echo EXTRACT_FAIL; exit 1; }
else
  echo ALREADY_EXTRACTED
fi
ls "$BASEDIR" | head -5

echo "=== [2] locate real split file ==="
SPLIT=$(find "$BASEDIR" -maxdepth 2 -name "split_by_name.pt" | head -1)
[ -z "$SPLIT" ] && SPLIT=/data/home/$USER/run/data/split_by_name.pt
if [ ! -f "$SPLIT" ]; then
  echo "SPLIT_NOT_FOUND"; ls -R "$BASEDIR" | head -30; exit 1
fi
echo "split at: $SPLIT"

echo "=== [3] mini split ==="
REPO=/data/home/$USER/run/vendor/DiffSBDD
python "$REPO/deploy_helper/make_split_mini.py" "$SPLIT" "$BASEDIR/split_by_name.pt" \
  || python /data/home/$USER/run/fgfr2/deploy/slurm/make_split_mini.py "$SPLIT" "$BASEDIR/split_by_name.pt"
echo "mini split written to $BASEDIR/split_by_name.pt (real one kept at $SPLIT)"

echo "=== [4] run official process_crossdock on mini split ==="
cd "$REPO"
python process_crossdock.py "$BASEDIR" \
  --outdir /data/home/$USER/run/data/ds_smoke_processed \
  --no_H 2>&1 | tail -25
echo "=== mini process exit: $? ==="
ls -la /data/home/$USER/run/data/ds_smoke_processed/ 2>/dev/null | head -10
echo "=== JOB_A_DONE ==="
