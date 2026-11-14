#!/bin/bash
#SBATCH --job-name=p1c_%j
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=20:00:00
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
# p1c_panel.sbatch -- B-line P1c baseline 4-receptor selectivity panel.
# One job = one (model, seed): fan out 4 receptors x BS_SLICES slices of the
# deterministic <=3000-mol subsample; then merge to s<seed>_panel.csv.
# Protocol frozen = armC dock-panel (ex=4, n_poses=5, gasteiger pdbqt,
# best pose -> score -> optimize; boxes hardcoded in driver).
# Usage: sbatch --export=ALL,BS_MODEL=flowr,BS_SEED=s2021,BS_ROOT=...,BS_GLOB=...[,BS_POCKET_REGEX=...,BS_SOURCE_NOTE=...] p1c_panel.sbatch
# Pure CPU work; GPU partition requires gres=gpu:1 (billing). Pends on
# GrpTRES=8 while armC runs -- expected, auto-starts after.
set -uo pipefail
export HOME=/data/home/$USER

# per-job dock env (avoids shared /dev/shm/envs/dock races with armC tail)
ENVD=/dev/shm/p1c_dockenv_${SLURM_JOB_ID}
mkdir -p "$ENVD"
tar xzf /data/home/$USER/run/envs/dock.tar.gz -C "$ENVD"
DOCK_PY=$ENVD/bin/python
if ! "$DOCK_PY" -c "import vina" 2>/dev/null; then
  tar xzf /data/home/$USER/run/data/sanity_gen/dock/vina_pkg/vina_offline.tar.gz -C "$ENVD/lib/python3.11/site-packages/" || true
fi
"$DOCK_PY" -c "import vina, rdkit" || { echo DOCK_ENV_FAIL; exit 1; }

BASE=/data/home/$USER/run/data/baseline_sel
OUT=$BASE/${BS_MODEL}
mkdir -p "$OUT" "$BASE/rec"
[ -f "$BASE/rec/4k33_rec.pdb" ] || cp /data/home/$USER/run/data/armB_gen_v2/rec/4k33_rec.pdb "$BASE/rec/"
DRIVER=/data/home/$USER/run/deploy/baseline_sel_dock.py
NSL=${BS_SLICES:-2}
REGEX_ARG=()
if [ -n "${BS_POCKET_REGEX:-}" ]; then REGEX_ARG=(--pocket-regex "$BS_POCKET_REGEX"); fi
NOTE=${BS_SOURCE_NOTE:-}

echo "=== P1C_PANEL model=${BS_MODEL} seed=${BS_SEED} slices=${NSL} host=$(hostname) start $(date) ==="
pids=()
for REC in FGFR1 FGFR2 FGFR3 FGFR4; do
  for ((k=0; k<NSL; k++)); do
    "$DOCK_PY" "$DRIVER" dock \
      --sdf-root "${BS_ROOT}" --glob "${BS_GLOB}" \
      --out-dir "$OUT" --model "${BS_MODEL}" --seed-tag "${BS_SEED}" \
      --source-note "${NOTE}" "${REGEX_ARG[@]}" \
      --receptor "$REC" --slice "$k" --nslices "$NSL" \
      --tmpdir /dev/shm/p1c_${BS_MODEL}_${BS_SEED}_${SLURM_JOB_ID} \
      >> "$OUT/${BS_SEED}_${REC}_sl${k}.log" 2>&1 &
    pids+=($!)
  done
done
RC=0
for p in "${pids[@]}"; do wait "$p" || RC=1; done
echo "=== P1C_DOCKS_RC $RC $(date) ==="

"$DOCK_PY" "$DRIVER" merge --dir "$OUT" --seed-tag "${BS_SEED}" || RC=1
rm -rf "$ENVD" /dev/shm/p1c_${BS_MODEL}_${BS_SEED}_${SLURM_JOB_ID}
echo "=== P1C_PANEL_${BS_MODEL}_${BS_SEED}_EXIT $RC $(date) ==="
exit $RC
