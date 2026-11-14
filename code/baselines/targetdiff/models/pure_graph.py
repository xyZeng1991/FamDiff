"""Pure-torch replacements for torch_geometric.nn.{knn_graph,radius_graph}.

PyG 2.8's knn_graph/radius_graph require pyg-lib>=0.6.0, which is NOT installed
in the frozen conda-pack targetdiff env on the compute node (offline, no
rebuild). These pure-torch implementations match PyG's semantics so the
vendored TargetDiff EGNN runs unchanged on torch2.7+cu128.

Semantics matched:
  - knn_graph(x, k=k, batch=batch, loop=False): for each node i, the k nearest
    neighbors of i WITHIN THE SAME MOLECULE (same batch index) are returned as
    sources; i is the target. Return shape (2, E) with dtype long, on x.device.
  - flow='source_to_target' (PyG default): edge_index[0]=source, edge_index[1]=target.
    (In TargetDiff's EGNN, src, dst = edge_index; hi, hj = h[dst], h[src]; so
    dst is the target node that gathers from its src neighbors.)
  - Self-loops are excluded (loop=False).
  - radius_graph(x, r=r, batch=batch, loop=False): edges within distance r in
    the same molecule, source_to_target flow.
"""
import torch


def knn_graph_pure(x, k, batch=None, flow='source_to_target', loop=True):
    """Pure-torch k-nearest-neighbor graph within each batch molecule.

    x: (N, 3) positions. batch: (N,) long molecule index (None => single mol).
    loop=True matches torch_geometric.nn.knn_graph's default (each node is its
    own nearest neighbor; TargetDiff relies on the self-loop for message passing).
    Returns edge_index (2, E) long on x.device, source_to_target flow.
    """
    N = x.shape[0]
    device, dtype = x.device, x.dtype
    if batch is None:
        batch = torch.zeros(N, dtype=torch.long, device=device)
    if loop:
        k = min(int(k), N)
    else:
        k = min(int(k), N - 1)
    # Pairwise distance matrix (N, N)
    d = torch.cdist(x, x, p=2)  # (N, N)
    same_mol = (batch[:, None] == batch[None, :])
    # Exclude cross-molecule pairs with a large sentinel; keep self iff loop.
    if loop:
        valid = same_mol
    else:
        valid = same_mol & ~torch.eye(N, dtype=torch.bool, device=device)
    big = d.max() + 1.0
    d_eff = torch.where(valid, d, torch.full_like(d, big))
    # For each target j, the k smallest valid distances (kNN).
    vals, idx = torch.topk(d_eff, k, dim=1, largest=False)  # (N, k)
    # Guard: if fewer than k valid neighbors, topk may return sentinel nodes.
    valid_k = vals < big - 0.5
    # Build edges: src=neighbor, dst=query (target).
    j = torch.arange(N, device=device).unsqueeze(1).expand(N, k)  # (N, k)
    src = idx.reshape(-1)
    dst = j.reshape(-1)
    m = valid_k.reshape(-1)
    src, dst = src[m], dst[m]
    if flow == 'source_to_target':
        edge_index = torch.stack([src, dst], 0)
    else:  # target_to_source
        edge_index = torch.stack([dst, src], 0)
    return edge_index


def radius_graph_pure(x, r, batch=None, flow='source_to_target', loop=False):
    """Pure-torch radius graph within each batch molecule (distance threshold)."""
    N = x.shape[0]
    device, dtype = x.device, x.dtype
    if batch is None:
        batch = torch.zeros(N, dtype=torch.long, device=device)
    d = torch.cdist(x, x, p=2)  # (N, N)
    same_mol = (batch[:, None] == batch[None, :])
    if loop:
        valid = same_mol & (d <= r)
    else:
        valid = same_mol & (d <= r) & ~torch.eye(N, dtype=torch.bool, device=device)
    src, dst = torch.where(valid)
    if flow == 'source_to_target':
        edge_index = torch.stack([src, dst], 0)
    else:
        edge_index = torch.stack([dst, src], 0)
    return edge_index
