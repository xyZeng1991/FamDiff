#!/bin/bash
#SBATCH --job-name=tdiff_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/data/home/$USER/run/logs/%j.out
#SBATCH --error=/data/home/$USER/run/logs/%j.err
#SBATCH --time=01:00:00

# TargetDiff env smoke test on torch2.7+cu128: unpack conda-pack, verify torch/PyG/scatter/sparse,
# and run a minimal EGNN forward using the vendored targetdiff code.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}

# --- unpack targetdiff conda-pack env ---
ENV_TAR=/data/home/$USER/run/envs/targetdiff.tar.gz
TMPENV=/tmp/tdiff_env_$SLURM_JOB_ID
mkdir -p "$TMPENV"
echo "=== unpacking conda-pack env ==="
tar -xzf "$ENV_TAR" -C "$TMPENV" 2>&1 | tail -3
echo "unpack done"

set +u
source "$TMPENV/bin/activate"
set -u
python -V

echo "=== torch/PyG versions ==="
python - <<'PY'
import torch, sys
print("torch", torch.__version__)
print("cuda avail", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
try:
    import torch_scatter
    print("torch_scatter", torch_scatter.__version__)
except Exception as e:
    print("torch_scatter IMPORT FAIL:", repr(e))
try:
    import torch_sparse
    print("torch_sparse", torch_sparse.__version__)
except Exception as e:
    print("torch_sparse IMPORT FAIL:", repr(e))
try:
    import torch_geometric
    print("torch_geometric", torch_geometric.__version__)
    from torch_geometric.nn import radius_graph, knn_graph
    print("radius_graph/knn_graph import OK")
except Exception as e:
    print("torch_geometric IMPORT FAIL:", repr(e))
PY

echo "=== EGNN forward smoke (vendored targetdiff code) ==="
python - <<'PY'
import sys, os
sys.path.insert(0, "/data/home/$USER/run/vendor/targetdiff")
import torch
torch.manual_seed(0)
from models.egnn import EGNN
# small synthetic batch: 2 mols, ~8 ligand + ~20 pocket atoms each
n_lig, n_poc = 8, 20
n_mol = 2
tot = n_mol*(n_lig+n_poc)
x = torch.randn(tot, 3)
h = torch.randn(tot, 32)
mask_ligand = torch.zeros(tot)
batch = torch.zeros(tot, dtype=torch.long)
for m in range(n_mol):
    s = m*(n_lig+n_poc)
    mask_ligand[s:s+n_lig] = 1
    batch[s:s+n_lig+n_poc] = m
model = EGNN(num_layers=3, hidden_dim=32, edge_feat_dim=4, num_r_gaussian=8, k=16,
             cutoff_mode='knn', update_x=True)
out = model(h, x, mask_ligand, batch)
print("EGNN forward OK, x shape", tuple(out['x'].shape), "h shape", tuple(out['h'].shape))
print("SMOKE PASSED")
PY
echo "=== smoke exit: $? ==="
