# fgfr2_model/energy_head.py
#
# STATUS (v3, 2026-09-06)
# works: infonce_permutation_loss/infonce_accuracy 数值行为已实证（初始=ln4≈1.386、
#   随机 acc=0.25，集群 pretest [2] + 09-02 run 12h 训练日志双确认）；margin_cap
#   数值行为（关闭=v2 逐位回归 / 大分隔梯度归零 / 小分隔不受影响）经 test_v3_cpu
#   本地断言
# known issues: margin_cap 只作用损失——日志 z± 仍取 raw 值（v3 设计口径，判据看
#   raw z 的有界性）
#
# 用途：负设计对比损失的可微代理打分头（P2 方案 §3.4 决策点 2 的落地实现）。
#   - EnergyHead：小 MLP，输入条件向量 c（或 [c; ligand_embed]），输出每图标量
#     z——"该配体在该条件下的结合分"。
#   - v1 contrastive_margin_loss：L_neg = mean(max(0, m − (z_pos − z_neg)))，
#     z_pos = c(e+,e−)，z_neg = 条件对换 c(e−,e+)。事后分析（2026-09-01）证实
#     iter ~600 即被"认口袋"式分类满足（对换条件可从 c 平凡区分）→ 梯度归零，
#     生成路径从未被训练——v1 仅保留用于旧 ckpt 兼容。
#   - v2 infonce_permutation_loss：负条件置换 InfoNCE——每样本
#     z_pos = z(c(e+ − e−_assigned), lig) 与 K 个 z(c(e+ − e−_shuffled), lig)
#     （batch 内其他样本的负口袋）做 softmax 交叉熵，assigned 为正类（类 0）。
#     候选间只有 e− 变化 → 认口袋捷径不可行（对换/身份信息不足以定位正类，
#     负口袋每 epoch 重采样、batch 组成随机洗牌 → 配对不可记忆），必须真正
#     读取负条件内容（v2 修订方案第 3 条，2026-09-01 定稿）。
#   - lambda_neg_schedule：λ_neg 调度——0 起步，warmup_iters 内线性升至
#     lambda_max（默认 5k iter → 0.1，P2 方案 §3.4/§6）。
#
# 全部为纯 torch 模块，不依赖 vendor。

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnergyHead(nn.Module):
    """条件能量打分头（P2 方案 §3.4）。

    输入模式：
      - input='cond'        : z = MLP(c)                    （仅条件）
      - input='cond_ligand' : z = MLP([c; ligand_embed])    （默认，条件+配体池化嵌入）
    输出：(B,) 每图一个标量。数值语义：越大 = 该配体在该条件下越相容。
    """

    def __init__(self, cond_dim, ligand_dim=0, hidden_dim=128, num_layers=2,
                 input_mode="cond_ligand"):
        super().__init__()
        assert input_mode in ("cond", "cond_ligand")
        self.input_mode = input_mode
        if input_mode == "cond_ligand":
            assert ligand_dim > 0, "cond_ligand 模式需要 ligand_dim > 0"
            in_dim = cond_dim + ligand_dim
        else:
            in_dim = cond_dim
        layers = []
        dim = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.SiLU())
            dim = hidden_dim
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, cond, ligand_embed=None):
        if self.input_mode == "cond_ligand":
            if ligand_embed is None:
                raise ValueError("EnergyHead(input_mode='cond_ligand') 需要 ligand_embed")
            x = torch.cat([cond, ligand_embed], dim=-1)
        else:
            x = cond
        return self.net(x).squeeze(-1)


def contrastive_margin_loss(z_pos, z_neg, margin=1.0):
    """[v1，已弃用] L_neg = mean(max(0, m − (z_pos − z_neg)))。仅旧 ckpt 路径兼容。"""
    return torch.clamp(margin - (z_pos - z_neg), min=0.0).mean()


def infonce_permutation_loss(z_pos, z_negs, tau=1.0, margin_cap=None, z_l2=0.0):
    """[v2] 负条件置换 InfoNCE（P2 §3.4 v2 修订方案）；v3 增 margin_cap + z_l2 锚。

    z_pos  : (B,) assigned 负条件下的能量头输出（正类 = 类 0）
    z_negs : (B, K) 置换负条件（batch 内其他样本的 e−）下的输出
    loss   = CE([z_pos, z_negs]/tau, 0)，每行候选间只有 e− 不同。

    margin_cap（v3，设计记录 §2）：hinge-cap——z_negs_eff = clamp(z_negs,
    min=z_pos.detach() − cap)。δ=z_pos−z_neg ≥ cap 后梯度对双方均归零
    （CE 平移不变，饱和损失 ln(1+K·e^{−cap/τ})），切除 v2 z⁻→-945 的通胀动力。
    floor 对 z_pos detach：被 clamp 列不给 z_pos 梯度，避免"解 clamp"耦合。
    cap=None（默认）= v2 行为逐位一致（兼容旧 ckpt 路径与对照实验）。

    z_l2（v3 补丁，2026-09-06 快速验证#1 事后分析）：z 共模锚——loss += z_l2·(mean(z_pos²)
    + mean(z_negs²))，作用于 **raw** z（clamp 只进 CE）。快速验证#1 实证：cap 饱和态
    对共模漂移零梯度 → z+==z-≈1e7 通胀、可分性溺死（L_neg 回卡 ln4）。锚给共模
    一个二次回复力（能量模型标准正则），|z| 平衡于 ~sqrt(CE梯度/z_l2) 量级。
    z_l2=0（默认）= 无锚（v2 行为）。
    """
    if margin_cap is not None and float(margin_cap) > 0:
        floor = (z_pos.detach() - float(margin_cap)).unsqueeze(1)
        z_negs_ce = torch.clamp(z_negs, min=floor)
    else:
        z_negs_ce = z_negs
    logits = torch.cat([z_pos.unsqueeze(1), z_negs_ce], dim=1) / float(tau)
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    loss = F.cross_entropy(logits, labels)
    if z_l2 and float(z_l2) > 0:
        loss = loss + float(z_l2) * (z_pos.pow(2).mean() + z_negs.pow(2).mean())
    return loss


def infonce_accuracy(z_pos, z_negs):
    """诊断：正类 rank-1 准确率（随机基线 = 1/(K+1)；→1 即"认口袋捷径"信号）。"""
    with torch.no_grad():
        logits = torch.cat([z_pos.unsqueeze(1), z_negs], dim=1)
        return (logits.argmax(dim=1) == 0).float().mean()


def lambda_neg_schedule(it, lambda_max=0.1, warmup_iters=5000):
    """λ_neg 调度：iter 0 时为 0，warmup_iters 内线性升至 lambda_max 后保持。

    P2 方案 §3.4：λ_neg 从 0 渐进到 0.1，warmup 5k iter（config 可调）。
    """
    if warmup_iters <= 0:
        return float(lambda_max)
    return float(lambda_max) * min(1.0, max(0.0, float(it)) / float(warmup_iters))
