#!/bin/bash
#SBATCH --job-name=p1c_prep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
# p1c_prep.sbatch -- B-line P1c prep: untar DiffSBDD libs + verify/extract
# MolCRAFT G2 generated.pt subset + seed baseline_sel rec dir.
# NOTE: pure-CPU work but GPU partitions only; expects to pend on GrpTRES
# while armC (1568154-61) holds all 8 cards -- by design, auto-starts after.
set -uo pipefail
export HOME=/data/home/$USER
BASE=/data/home/$USER/run/data/baseline_sel
mkdir -p "$BASE/rec" "$BASE/diffsbdd_src" /data/home/$USER/run/logs
cp -n /data/home/$USER/run/data/armB_gen_v2/rec/4k33_rec.pdb "$BASE/rec/" || true

echo "=== P1C_PREP start $(date) ==="
# 1) DiffSBDD libs (uploaded as tgz by P1c driver)
TGZ=$BASE/diffsbdd_src.tgz
if [ -f "$TGZ" ]; then
  if [ ! -f "$BASE/diffsbdd_src/.untar_done" ]; then
    tar xzf "$TGZ" -C "$BASE/diffsbdd_src" && touch "$BASE/diffsbdd_src/.untar_done"
  fi
  echo "diffsbdd counts:"
  for s in s2021 s2022 s2023; do
    echo "  $s: $(ls $BASE/diffsbdd_src/$s/*.sdf 2>/dev/null | wc -l) sdf"
  done
else
  echo "MISSING $TGZ"; exit 1
fi

# 2) MolCRAFT generated.pt verify + extract (molcraft env: torch+rdkit)
source /data/home/$USER/run/miniforge3/etc/profile.d/conda.sh
conda activate molcraft
export WANDB_MODE=disabled
python /data/home/$USER/run/deploy/mc_pt_extract.py
MC_RC=$?
echo "=== MC_EXTRACT_RC $MC_RC ==="

# 3) sanity listing for the ledger
echo "flowr/p2mol raw counts:"
for s in s2021 s2022 s2023; do
  echo "  flowr $s: $(ls /data/home/$USER/run/data/flowr_gen/$s/sdf/*.sdf 2>/dev/null | wc -l)"
  echo "  p2mol $s: $(find /data/home/$USER/run/data/p2mol_gen/$s -name '*.sdf' | wc -l)"
  echo "  mc_src $s: $(ls $BASE/mc_src/$s/*.sdf 2>/dev/null | wc -l)"
done
echo "=== P1C_PREP_EXIT 0 $(date) === (MC_EXTRACT_RC=$MC_RC; nonzero => resample fallback needed)"
exit 0
