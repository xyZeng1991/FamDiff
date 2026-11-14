# fgfr2_model/v3_context.py
#
# STATUS (v3, 2026-09-06)
# works: 本文件全部原语经 scripts/test_v3_cpu.py 本地 CPU 断言（无 vendor/torch_scatter
#   依赖）；compose_context_triple 与 vendor compose_context 的逐元素相等性由集群
#   pretest_v3 在 GPU 侧断言（CPU 侧无 vendor）
# known issues: select_core_nodes 的 topk 在等距并列时按索引序取（确定性，可复现）
# unverified assumptions: 负池原子数分布 p95<512（offset/max_atoms 默认值依据，由
#   pretest_v3 打印池统计核实）
#
# 用途：v3 深层方向（负口袋原子进图上下文，已归档记录 §3 算法侧选项）的纯 torch 原语。
#
#   本模块刻意不 import vendor / torch_scatter / torch_geometric：
#   - contrastive_model（GPU/集群侧）从这里取原语拼进 forward；
#   - test_v3_cpu（本地 CPU 侧）直接测原语，无需 vendor 栈。
#   聚合用 index_add_ 纯 torch 实现（与 torch_scatter.scatter_mean 数值等价）。

import torch

DEFAULT_NEG_OFFSET = 10.0   # 负口袋质心相对主口袋质心（原点）的规范偏移（Å，+x）
DEFAULT_NEG_MAX_ATOMS = 512  # 每图负上下文原子上限（取距质心最近 N 个）


def graph_sizes(batch, num_graphs=None):
    """每图节点数 (B,)——torch.bincount 即 scatter 计数。"""
    if num_graphs is None:
        num_graphs = int(batch.max().item()) + 1
    return torch.bincount(batch, minlength=num_graphs)


def scatter_mean_pure(x, batch, num_graphs):
    """纯 torch scatter_mean（数值等价 torch_scatter.scatter_mean(dim=0)）。"""
    size = graph_sizes(batch, num_graphs)
    dim = x.size(1) if x.dim() == 2 else 1
    out = x.new_zeros((num_graphs,) + x.shape[1:])
    out.index_add_(0, batch, x)
    cnt = size.clamp(min=1).to(x.dtype)
    if x.dim() == 2:
        return out / cnt.view(-1, 1)
    return out / cnt.view(-1, *([1] * (x.dim() - 1)))


def center_per_graph(pos, batch, num_graphs):
    """按图去质心（等价 contrastive_model._center_neg_pos 的语义，纯 torch）。"""
    centroid = scatter_mean_pure(pos, batch, num_graphs)
    return pos - centroid[batch]


def select_core_nodes(pos, batch, num_graphs, max_atoms):
    """每图取距自身质心最近的 max_atoms 个节点（确定性核心子集）。

    返回 LongTensor 索引（全局、升序），图内原子数 <= max_atoms 时全保留。
    训练与采样共用（单一真源：截断语义只在此处定义一次）。
    """
    device = pos.device
    centroid = scatter_mean_pure(pos, batch, num_graphs)
    d2 = ((pos - centroid[batch]) ** 2).sum(-1)
    sizes = graph_sizes(batch, num_graphs)
    limit = int(max_atoms)
    if int(sizes.max().item()) <= limit:
        return torch.arange(pos.size(0), device=device)
    keep = torch.zeros(pos.size(0), dtype=torch.bool, device=device)
    offset = 0
    for g in range(num_graphs):
        n = int(sizes[g].item())
        if n <= limit:
            keep[offset:offset + n] = True
        else:
            local = d2[offset:offset + n]
            _, idx = torch.topk(local, k=limit, largest=False)
            keep[offset + idx] = True
        offset += n
    return keep.nonzero(as_tuple=False).view(-1)


def neg_context_positions(pos, batch, num_graphs, offset):
    """负上下文坐标 = 去自身质心 + 规范偏移 offset·x̂（设计记录 §1.2）。

    幂等：入参已去质心时再减质心为 no-op。训练 get_diffusion_loss 与采样
    sample_diffusion 的前置 _center_neg_pos 与此兼容（双重去质心无害）。
    """
    centered = center_per_graph(pos, batch, num_graphs)
    shift = pos.new_tensor([float(offset), 0.0, 0.0])
    return centered + shift


def compose_context_triple(h_protein, h_neg, h_ligand,
                           pos_protein, pos_neg, pos_ligand,
                           batch_protein, batch_neg, batch_ligand):
    """三组节点组图（v3）：ctx = protein ⊕ neg（同为上下文），ligand 单列。

    逐行镜像 vendor models/common.py:132-149 compose_context 的 stable-sort 语义
    （含 batch 排序稳定性与 mask 构造），仅把"protein 入参"换成"protein⊕neg"。
    mask_ligand 只标记配体节点——neg 原子与蛋白同属上下文（坐标不更新、不参与
    去噪目标，vendor EnBaseLayer/uni_transformer 的 x 更新天然乘 mask_ligand）。
    """
    h_ctx = torch.cat([h_protein, h_neg], dim=0)
    pos_ctx = torch.cat([pos_protein, pos_neg], dim=0)
    batch_ctx = torch.cat([batch_protein, batch_neg], dim=0)
    batch_all = torch.cat([batch_ctx, batch_ligand], dim=0)
    sort_idx = torch.sort(batch_all, stable=True).indices
    mask_ligand = torch.cat([
        torch.zeros([batch_ctx.size(0)], device=batch_all.device).bool(),
        torch.ones([batch_ligand.size(0)], device=batch_all.device).bool(),
    ], dim=0)[sort_idx]
    return (torch.cat([h_ctx, h_ligand], dim=0)[sort_idx],
            torch.cat([pos_ctx, pos_ligand], dim=0)[sort_idx],
            batch_all[sort_idx],
            mask_ligand)


def roll_graphs(x, batch, num_graphs, shift=1):
    """跨图置换节点张量：图 g 的内容整体映射到图 (g+shift)%B（图内顺序保持）。

    用于旋钮诊断（normal vs rolled 负上下文）。要求 num_graphs >= 2 且
    shift % num_graphs != 0（无不动点）。注意图规模可不等：置换后 batch 按
    目的图重新标号（out_sizes[g] = sizes[(g-shift)%B]）。
    返回 (x_rolled, batch_rolled)。
    """
    assert num_graphs >= 2, "roll_graphs 需要 >=2 图"
    sizes = graph_sizes(batch, num_graphs)
    offset = torch.cat([torch.zeros(1, dtype=torch.long, device=x.device),
                        torch.cumsum(sizes, 0)[:-1]])
    src_graph = (torch.arange(num_graphs, device=x.device) - shift) % num_graphs
    # 目的图 g 的第 j 个节点 ← 源图 src_graph[g] 的第 j 个节点
    index = torch.cat([offset[g] + torch.arange(int(sizes[g].item()), device=x.device)
                       for g in src_graph.tolist()])
    out_sizes = sizes[src_graph]
    batch_rolled = torch.repeat_interleave(
        torch.arange(num_graphs, device=x.device), out_sizes)
    return x[index], batch_rolled


def knob_connectivity_probe(model, protein_pos, protein_v, batch_protein,
                             ligand_pos, ligand_v, batch_ligand,
                             neg_pos, neg_v, batch_neg,
                             time_step=None, seed=20210906):
    """旋钮连通性诊断（设计记录 §3）：同批次 normal vs rolled 负条件的输出散度。

    确定性：fork_rng + 固定 seed；两次前向前各自重播种（forward 自身应无 RNG，
    重播种只为防御）。散度 = mean‖Δx̂₀‖（配体原子，Å；C0 模型即 x₀ 预测差）。
    模型侧依赖（alphas_cumprod/q_v_sample/num_classes）均为 vendor ScorePosNet3D
    既有接口，延迟到调用时解析——本模块导入期零 vendor 依赖。
    """
    num_graphs = int(batch_protein.max().item()) + 1
    assert num_graphs >= 2, "knob probe 需要 batch>=2（置换无意义）"
    device = protein_pos.device
    if time_step is None:
        time_step = torch.full((num_graphs,), model.num_timesteps // 2,
                               dtype=torch.long, device=device)

    with torch.no_grad(), torch.random.fork_rng():
        # 主侧按 protein 质心对齐（与训练口径一致）
        centroid = scatter_mean_pure(protein_pos, batch_protein, num_graphs)
        p_pos = protein_pos - centroid[batch_protein]
        l_pos = ligand_pos - centroid[batch_ligand]

        torch.manual_seed(seed)
        a = model.alphas_cumprod.index_select(0, time_step)[batch_ligand].unsqueeze(-1)
        eps = torch.randn_like(l_pos)
        x_t = a.sqrt() * l_pos + (1.0 - a).sqrt() * eps
        num_classes = model.num_classes
        x0_onehot = torch.nn.functional.one_hot(ligand_v, num_classes).float()
        log_v0 = torch.log(x0_onehot.clamp(min=1e-30))
        v_t, _ = model.q_v_sample(log_v0, time_step, batch_ligand)

        neg_pos_r, batch_neg_r = roll_graphs(neg_pos, batch_neg, num_graphs, shift=1)
        neg_v_r, _ = roll_graphs(neg_v, batch_neg, num_graphs, shift=1)

        torch.manual_seed(seed + 1)
        preds_a = model(protein_pos=p_pos, protein_v=protein_v,
                        batch_protein=batch_protein,
                        init_ligand_pos=x_t, init_ligand_v=v_t,
                        batch_ligand=batch_ligand, time_step=time_step,
                        neg_protein_pos=neg_pos, neg_protein_v=neg_v, batch_neg=batch_neg)
        torch.manual_seed(seed + 1)
        preds_b = model(protein_pos=p_pos, protein_v=protein_v,
                        batch_protein=batch_protein,
                        init_ligand_pos=x_t, init_ligand_v=v_t,
                        batch_ligand=batch_ligand, time_step=time_step,
                        neg_protein_pos=neg_pos_r, neg_protein_v=neg_v_r,
                        batch_neg=batch_neg_r)

    div = (preds_a["pred_ligand_pos"] - preds_b["pred_ligand_pos"]).norm(dim=-1)
    return {
        "knob_div": float(div.mean()),
        "knob_div_max": float(div.max()),
        "num_graphs": num_graphs,
    }
