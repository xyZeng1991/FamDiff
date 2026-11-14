#!/bin/bash
#SBATCH --job-name=p2mol_smp2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
# 23c_p2mol_sample_noinit.sbatch — P2MOL 采样（mask_init=False / 无初始化池版）
# 本文件 2026-08-30 从 Slurm spool 字节级恢复（job 1491774_2，R243 全补丁版）
# 用法：数组 sbatch --array=0-5 --export=SEED=2022 23c_p2mol_sample_noinit.sbatch
#       单段 sbatch --export=SEED=2022,ID_START=50,ID_END=51 23c_p2mol_sample_noinit.sbatch
set -o pipefail
export HOME=/data/home/$USER  # R226: some compute nodes have broken $HOME (LDAP hiccup) -> conda/paths die
source /data/home/$USER/run/miniforge3/etc/profile.d/conda.sh
conda activate targetdiff
hash -r 2>/dev/null; command -v python >/dev/null || export PATH=/data/home/$USER/run/miniforge3/envs/targetdiff/bin:$PATH
cd /data/home/$USER/run/vendor/Pocket2Mol
export P2MOL_MAX_PROT_ATOMS=3500
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
echo "=== p2mol sample NOINIT start $(date) SEED=$SEED ==="
CKPT=$(ls -t logs_fgfr2_s${SEED}_seq/*/checkpoints/*.pt 2>/dev/null | head -1)
echo "ckpt=$CKPT"
sed -i "s#^    checkpoint: .*#    checkpoint: ${CKPT}#" configs/sample_s${SEED}_seq_noinit.yml
[ -z "$CKPT" ] && { echo "no ckpt for seed $SEED"; exit 1; }
# R243: verify ckpt is loadable (guards NFS 0-byte / quota-truncated writes)
python - "$CKPT" <<'CKEOF'
import sys, torch, time
ck=sys.argv[1]
for i in range(3):
    try:
        d=torch.load(ck, map_location='cpu', weights_only=False)
        assert 'model' in d or 'state_dict' in d
        print(f"[R243] ckpt load OK ({ck})"); sys.exit(0)
    except Exception as e:
        print(f"[R243] load attempt {i+1} failed: {type(e).__name__}: {e}", flush=True); time.sleep(60)
print("[R243] CKPT_LOAD_FAIL", ck, flush=True); sys.exit(42)
CKEOF
[ $? -ne 0 ] && { echo "=== CKPT_LOAD_FAIL exit ==="; exit 42; }
OUT=/data/home/$USER/run/data/p2mol_gen/s${SEED}
mkdir -p "$OUT"
# R206: array-shard over the 53 valid test ids (cap-filtered)
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  ID_START=$((SLURM_ARRAY_TASK_ID * 9))
  ID_END=$((ID_START + 8))
  [ $ID_END -gt 52 ] && ID_END=52
else
  ID_START=${ID_START:-0}; ID_END=${ID_END:-52}
fi
echo "=== shard ATID=${SLURM_ARRAY_TASK_ID:-NA} ids ${ID_START}-${ID_END} ==="
for i in $(seq $ID_START $ID_END); do
  if [ -f "$OUT/id_${i}/GEN_DONE" ]; then continue; fi
  python sample.py --config configs/sample_s${SEED}_seq_noinit.yml --outdir "$OUT/id_${i}" -i $i \
    && touch "$OUT/id_${i}/GEN_DONE" \
    && find "$OUT/id_${i}" -name "*.pt" -size +20M -delete
  # R229: strip giant intermediates immediately (quota!) - SDF/SMILES kept
  echo "=== id $i done $(date) ==="
done
echo "=== ALL DONE $(date) ==="
