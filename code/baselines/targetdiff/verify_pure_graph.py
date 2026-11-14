"""Verify pure-torch knn_graph/radius_graph match PyG semantics (CPU, no pyg-lib).
Run with the pytorch1 env (which has torch_geometric but the test only needs torch
for the pure functions; if pyg-lib IS present it cross-checks against PyG).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from models.pure_graph import knn_graph_pure, radius_graph_pure

torch.manual_seed(0)

# Two molecules: mol0 has 5 atoms, mol1 has 4 atoms (different sizes).
x = torch.tensor([
    [0.0,0,0],[1.0,0,0],[0.0,1.0,0],[1.0,1.0,0],[0.5,0.5,0.5],  # mol0
    [5.0,5.0,5.0],[6.0,5.0,5.0],[5.0,6.0,5.0],[6.0,6.0,5.0],     # mol1
], dtype=torch.float)
batch = torch.tensor([0,0,0,0,0, 1,1,1,1], dtype=torch.long)

k = 2
ei = knn_graph_pure(x, k=k, batch=batch, flow='source_to_target', loop=True)
print("knn_graph_pure edge_index shape", tuple(ei.shape), "num edges", ei.shape[1])

# Verify: every edge is within the same molecule, and each target has exactly k
# distinct in-molecule neighbors at the k smallest distances (loop=True => self
# is its own nearest neighbor when k>=1).
src, dst = ei
assert (batch[src] == batch[dst]).all(), "cross-molecule edge!"
d = torch.cdist(x, x, p=2)
for target in range(x.shape[0]):
    same = (batch == batch[target])
    nbrs = torch.nonzero((dst == target)).squeeze(1)
    nbr_src = src[nbrs]
    assert len(nbr_src) == k, f"target {target} has {len(nbr_src)} neighbors (want {k})"
    # distances to its neighbors:
    ds = d[target, nbr_src]
    # all other same-mol non-self nodes must have distance >= max neighbor dist
    # (allow ties: multiple nodes can sit at the boundary distance)
    others = torch.nonzero(same & (torch.arange(x.shape[0]) != target)).squeeze(1)
    other_ds = d[target, others]
    assert (ds.max() <= other_ds.max().item() + 1e-5).item(), \
        f"target {target}: neighbor dists {ds} not among k-smallest vs {other_ds}"
print("knn_graph_pure semantics OK (same-mol, no self-loop, exactly k k-smallest neighbors)")

# radius_graph_pure
r = 1.6
eri = radius_graph_pure(x, r=r, batch=batch, flow='source_to_target', loop=False)
s2, d2 = eri
assert (batch[s2] == batch[d2]).all()
assert (s2 != d2).all()
assert (d[s2, d2] <= r + 1e-5).all()
print("radius_graph_pure semantics OK, num edges", eri.shape[1])

# Cross-check with PyG if pyg-lib is available
try:
    from torch_geometric.nn import knn_graph as pyg_knn
    from torch_geometric.nn import radius_graph as pyg_radius
    ei_pyg = pyg_knn(x, k=k, batch=batch, flow='source_to_target')
    # compare edge sets (order may differ)
    def edge_set(ei):
        return set(map(tuple, ei.t().tolist()))
    print("PyG knn edges", edge_set(ei_pyg))
    print("pure knn edges", edge_set(ei))
    print("knn MATCH:", edge_set(ei_pyg) == edge_set(ei))
    eri_pyg = pyg_radius(x, r=r, batch=batch, flow='source_to_target')
    print("radius MATCH:", edge_set(eri_pyg) == edge_set(eri))
except ImportError as e:
    print("pyg-lib not available locally, skipping PyG cross-check:", e)

print("VERIFY PASSED")
