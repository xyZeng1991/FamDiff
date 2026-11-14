# fgfr2_model/contrastive_model_v4b1.py
#
# STATUS (v4_b1, 2026-10-04)
# works: 本文件 = contrastive_model.py（v3 版）的 B1 修改版；v1/v2/v3 三代对
#   sanity 置换检验全部 FAIL（p=0.5527 / 0.6446 / 0.96，见已归档记录），B1 为家族条件注入的第四次尝试——**显式家族标签 embedding**
# works: 单变量声明（相对 v2，本代唯一差异）：
#   v4_b1 = v2 机制（差分编码 + FiLM 注入 + 置换 InfoNCE，均不改动）
#         + self.family_emb = nn.Embedding(N_FAMILY, hidden)（**零初始化**）
#   注入点：条件向量 c 在进 FiLM 前 c = c + family_emb(family_idx)。
#   零初始化 → t=0 时加法注入为加 0，行为与 v2 **逐位一致**（恒等起步，与
#   FiLM γ/β 零初始化同一哲学）；family_idx=None → 显式零向量（向后兼容）。
#   不带 v3 负上下文节点（version 3 代码路径原样保留、B1 不启用）。
# known issues: 家族标签来自 anno_master.csv 的 protein_filename join
#   （triple_dataset_v4b1），ambiguous(574)/no_mapping(261) 归 unknown(7)；
#   unknown 是真实第 8 类（有自己的 embedding 行，训练中可分化）
# unverified assumptions: 家族标签信息经加法注入能被去噪主干实际使用
#   （v1–v3 该通道均未生效）——由 B1 快速验证的 family_knob_probe 散度增长 + sanity
#   置换检验（sanity_permutation_test_b1，置换 family_idx 本身）判定
#
# 用途：家族对比条件编码分数模型（P2 方案 §4 架构主创新的 B1 版实现）。
#
#   ContrastiveScoreModel 继承 vendor ScorePosNet3D（baselines/targetdiff/
#   models/molopt_score_model.py:198），薄封装改造：
#
#   1. 口袋 encoder（新增，复用 vendor models/egnn.py 的 EGNN，update_x=False）：
#      蛋白侧 → scatter_mean 池化 → 图级嵌入 e_pocket / e_neg。
#   2. 条件注入层：
#      v2（FiLM，2026-09-01 定稿）：c = MLP(e_pocket − e_neg) 差分编码；
#      注入点位于 vendor forward 的配体原子嵌入之后、compose_context 之前
#      （molopt_score_model.py:334/:340 之间）——FiLM 调制
#      ligand_h = ligand_h * (1 + γ(c)) + β(c)（γ/β 零初始化）。
#      v3（上下文注入，2026-09-06，B1 不启用但代码路径保留）：负口袋原子作为
#      图上下文节点直接进 refine_net 消息传递图（独立 neg_context_emb +
#      node_indicator 第三值 -1 + 规范偏移 offset·x̂ + 每图核心截断）。
#      v4_b1（本版新增）：**显式家族标签条件**——家族 idx（N_FAMILY=8：
#      fgfr1/2/3/4 + other_rtk/non_rtk_kinase/non_kinase + unknown）经
#      nn.Embedding(N_FAMILY, hidden)（零初始化）在 c 进 FiLM 前加法注入：
#      c = cond_mlp(e+ − e−) + family_emb(family_idx)。
#      InfoNCE 对称处理：z_pos 用含家族的 c、z_neg 候选列同样加 family_emb
#      （家族标签属于正口袋、跨候选恒定 → 候选间仍只有 e− 变化，InfoNCE
#      语义与 v2 严格一致，不引入"认家族"捷径通道）。
#      condition.mode=naive（臂 C 开关）时 c = e_pocket 原样、负分支不参与，
#      且**不加家族**（naive 路径与 v2 naive 逐位一致，臂 C 可比性保持）。
#   3. 能量头代理打分（P2 §3.4 v2）：get_diffusion_loss 额外返回
#      z_pos/z_negs/L_neg/acc_neg——负条件置换 InfoNCE：每样本
#      z_pos = z(c(e+ − e−_assigned), lig) 与 K 个 z(c(e+ − e−_shuffled), lig)
#      （batch 内其他样本负口袋）softmax 交叉熵，assigned 为正类。
#
#   版本（version 缺省 = 1 → 旧 ckpt 兼容；v1/v2/v3 载入路径原样保留）：
#     v1（已弃用）：c = MLP([e+; e−]) concat；加性偏置注入；铰链损失。
#     v2：c = MLP(e+ − e−)；FiLM 注入；置换 InfoNCE。
#     v3：v2 全套 + 负口袋原子进图上下文 + InfoNCE margin cap（FAIL p=0.96）。
#     v4_b1：v2 全套 + 显式家族标签 embedding（零初始化加法注入）。
#       B1 微调起点 = vendor ckpt 380000.pt（ScorePosNet3D 本体 384 键，不含
#       任何 contrastive 分支）→ warm_start_from_vendor.py strict=False 装载
#       + 键集合断言 + 存可 --resume 的 warm ckpt（见该脚本）。
#
#   继承而非组合的理由：扩散数学（q_v_*/posterior/sample_time 等 30+ 方法）全部
#   原样复用，仅重写 forward / get_diffusion_loss / sample_diffusion 三个方法的
#   函数体（其中 ~90% 行为与 vendor 一致，改造点集中在条件注入与 neg 透传）；
#   checkpoint 结构与 vendor 训练/采样脚本约定兼容（'config'/'model' 键）。

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean
from tqdm.auto import tqdm

from fgfr2_model import ensure_vendor_on_path

ensure_vendor_on_path()

from models.common import MLP, compose_context  # noqa: E402  (vendor)
from models.egnn import EGNN  # noqa: E402  (vendor)
from models.molopt_score_model import (  # noqa: E402  (vendor)
    ScorePosNet3D,
    center_pos,
    index_to_log_onehot,
    log_sample_categorical,
)

from fgfr2_model.energy_head import (
    EnergyHead,
    contrastive_margin_loss,
    infonce_permutation_loss,
    infonce_accuracy,
)  # noqa: E402
from fgfr2_model.v3_context import (  # noqa: E402  (纯 torch，无 vendor 依赖)
    DEFAULT_NEG_MAX_ATOMS,
    DEFAULT_NEG_OFFSET,
    center_per_graph,
    compose_context_triple,
    neg_context_positions,
    scatter_mean_pure,
    select_core_nodes,
)

# ==== B1 家族标签条件（v4_b1 新增） =========================================
# N_FAMILY / FAMILY_TO_IDX 为全链路单一真源：triple_dataset_v4b1（样本侧标注
# join）、sanity_permutation_test_b1（生成侧条件）、check_fgfr_train_support
# （开训门禁，本地副本由 test_v4_cpu [7] 校验一致）均以此为准。
# unknown=7：anno_master 的 ambiguous(574)/no_mapping(261)/未知名兜底——是真实
# 第 8 类（有独立 embedding 行），不抛错、由数据侧计数暴露。
N_FAMILY = 8
FAMILY_NAMES = ("fgfr1", "fgfr2", "fgfr3", "fgfr4",
                "other_rtk", "non_rtk_kinase", "non_kinase", "unknown")
FAMILY_TO_IDX = {name: i for i, name in enumerate(FAMILY_NAMES)}
UNKNOWN_FAMILY_IDX = FAMILY_TO_IDX["unknown"]   # = 7
# neg_labels.json 的短名（F1/F3/F4）兼容（家族标注 anno 侧不出现，防御性接受）
_FAMILY_ALIASES = {"f1": "fgfr1", "f2": "fgfr2", "f3": "fgfr3", "f4": "fgfr4"}


def family_label_to_idx(label):
    """标注侧家族字符串 → 家族 idx（大小写/空白归一；空值/ambiguous/no_mapping/
    未知名 → unknown=7，不抛错——B1 口径：查不到由调用方计数暴露 stats）。"""
    key = str(label).strip().lower()
    if not key or key in ("ambiguous", "no_mapping", "nan", "none", "na", "unknown"):
        return UNKNOWN_FAMILY_IDX
    key = _FAMILY_ALIASES.get(key, key)
    return FAMILY_TO_IDX.get(key, UNKNOWN_FAMILY_IDX)


def family_idx_to_name(idx):
    """家族 idx → 名称（manifest/日志用；越界返回 invalid 标记）。"""
    i = int(idx)
    return FAMILY_NAMES[i] if 0 <= i < N_FAMILY else "invalid(%d)" % i


class ContrastiveScoreModel(ScorePosNet3D):
    """家族对比条件编码的 TargetDiff 分数模型（P2 §3/§4；B1 = v2 + 显式家族条件）。

    ctor 额外读取 config 的两个子段（均可缺省，缺省值见代码）：
      model.pocket_encoder : {num_layers, hidden_dim, k, edge_feat_dim,
                              num_r_gaussian, act_fn, norm}
      condition_config     : {mode: contrastive|naive, version: 1|2|3|4, margin,
                              infonce_k, infonce_tau, infonce_margin_cap,
                              neg_context: {offset, max_atoms},
                              energy_head: {input, hidden_dim, num_layers}}

    版本（v4_b1 设计记录见 preregistrations/）：
      v1（已弃用）：c = MLP([e+; e−]) concat；加性偏置注入；铰链损失。
      v2：c = MLP(e+ − e−) 差分编码；FiLM 注入（γ/β 零初始化恒等起步）；
          损失 = 负条件置换 InfoNCE。
      v3：v2 全套 + 负口袋原子进图上下文 + InfoNCE z⁻ margin cap（FAIL）。
      v4_b1：v2 全套 + family_emb 零初始化加法注入（单变量对照 = v2）。
    """

    def __init__(self, config, protein_atom_feature_dim, ligand_atom_feature_dim,
                 condition_config=None):
        super().__init__(config, protein_atom_feature_dim, ligand_atom_feature_dim)

        cc = condition_config or {}
        self.condition_mode = str(cc.get("mode", "contrastive"))
        assert self.condition_mode in ("contrastive", "naive"), self.condition_mode
        self.condition_version = int(cc.get("version", 1))
        assert self.condition_version in (1, 2, 3, 4), self.condition_version
        self.margin = float(cc.get("margin", 1.0))

        # InfoNCE z⁻ margin cap + z 共模锚（v3 新增；缺省 None/0 → v1/v2 行为逐位不变）
        _mc = cc.get("infonce_margin_cap", None)
        self.infonce_margin_cap = (float(_mc)
                                   if (_mc is not None and float(_mc) > 0) else None)
        _zl = cc.get("infonce_z_l2", None)
        self.infonce_z_l2 = float(_zl) if (_zl is not None and float(_zl) > 0) else 0.0

        # ---- 口袋 encoder（vendor EGNN 复用；坐标不更新，仅取节点表征池化） ----
        enc_cfg = getattr(config, "pocket_encoder", None) or {}
        enc_hidden = int(enc_cfg.get("hidden_dim", self.hidden_dim))
        self.pocket_encoder = EGNN(
            num_layers=int(enc_cfg.get("num_layers", 3)),
            hidden_dim=enc_hidden,
            edge_feat_dim=int(enc_cfg.get("edge_feat_dim", 4)),
            num_r_gaussian=int(enc_cfg.get("num_r_gaussian", 20)),
            k=int(enc_cfg.get("k", 16)),
            cutoff_mode=str(enc_cfg.get("cutoff_mode", "knn")),
            update_x=False,
            act_fn=str(enc_cfg.get("act_fn", "relu")),
            norm=bool(enc_cfg.get("norm", True)),
        )
        assert enc_hidden == self.hidden_dim, "pocket_encoder.hidden_dim 需与主模型一致（复用蛋白嵌入层）"

        # ---- 条件注入层 ----
        emb_dim = self.hidden_dim - 1 if self.config.node_indicator else self.hidden_dim
        if self.condition_version >= 2:
            # v2/v3/v4_b1：差分编码 c = MLP(e+ − e−) + FiLM 注入（γ/β 零初始化 → 初始恒等）
            self.cond_mlp = MLP(self.hidden_dim, self.hidden_dim, self.hidden_dim,
                                num_layer=2, norm=True, act_fn="relu")
            self.film_gamma = nn.Linear(self.hidden_dim, emb_dim)
            self.film_beta = nn.Linear(self.hidden_dim, emb_dim)
            nn.init.zeros_(self.film_gamma.weight)
            nn.init.zeros_(self.film_gamma.bias)
            nn.init.zeros_(self.film_beta.weight)
            nn.init.zeros_(self.film_beta.bias)
            self.infonce_k = int(cc.get("infonce_k", 3))
            self.infonce_tau = float(cc.get("infonce_tau", 1.0))
        else:
            # v1（旧 ckpt 兼容）：concat + 加性偏置
            self.cond_mlp = MLP(2 * self.hidden_dim, self.hidden_dim, self.hidden_dim,
                                num_layer=2, norm=True, act_fn="relu")
            self.cond_bias = nn.Linear(self.hidden_dim, emb_dim)

        if self.condition_version == 3:
            # ---- v3：负上下文节点（设计记录 §1；B1 不启用，路径保留） ----
            ncc = cc.get("neg_context", None) or {}
            self.neg_offset = float(ncc.get("offset", DEFAULT_NEG_OFFSET))
            self.neg_max_atoms = int(ncc.get("max_atoms", DEFAULT_NEG_MAX_ATOMS))
            # 独立嵌入层 = 可区分标记之一（protein_atom_emb 权重独立；特征 schema 同构
            # 27 维 = 6 元素 one-hot + 20 氨基酸 + 1 backbone，transforms.py:115-132）
            self.neg_context_emb = nn.Linear(protein_atom_feature_dim, emb_dim)

        if self.condition_version == 4:
            # ---- v4_b1：显式家族标签条件（本代唯一新增分支） ----
            # 占位标记：实际构造移到 __init__ 末尾（energy_head 之后）——
            # nn.Embedding 默认 reset_parameters 会消耗 RNG，若插在共享分支之前，
            # 同 seed 下 v4_b1 与 v2 的 energy_head 等后续分支初始化将漂移，
            # 破坏"恒等起步 = 与 v2 逐位一致"契约（test_v4_cpu [2] 断言）。
            self.n_family = N_FAMILY

        # ---- 能量头（P2 §3.4 可微代理打分） ----
        eh_cfg = cc.get("energy_head", None) or {}
        self.energy_head = EnergyHead(
            cond_dim=self.hidden_dim,
            ligand_dim=self.hidden_dim,
            hidden_dim=int(eh_cfg.get("hidden_dim", 128)),
            num_layers=int(eh_cfg.get("num_layers", 2)),
            input_mode=str(eh_cfg.get("input", "cond_ligand")),
        )

        if self.condition_version == 4:
            # 零初始化 → 恒等起步（t=0 时 c+0=c，与 v2 逐位一致；与 FiLM γ/β 零初始化
            # 同一哲学：初始不动行为，分化由损失驱动）。置于全部共享分支之后构造
            # （Embedding 默认初始化消耗 RNG，见上）——同 seed 下 v2/v4_b1 模型的
            # 共享参数逐位相同（test_v4_cpu [2] 依赖此性质）。
            self.family_emb = nn.Embedding(N_FAMILY, self.hidden_dim)
            nn.init.zeros_(self.family_emb.weight)

    # ------------------------------------------------------------------
    # 口 pocket 编码与条件构造
    # ------------------------------------------------------------------

    def _encode_pocket(self, protein_pos, protein_v, batch_protein):
        """蛋白口袋 → 图级嵌入 (B, hidden_dim)。复用父类 protein_atom_emb 作输入嵌入。

        protein_v 统一 .float()：FeaturizeProteinAtom 输出为整数编码（Long），
        linear 层要求 float（对齐训练侧 batch.protein_atom_feature.float() 的口径）。
        """
        h = self.protein_atom_emb(protein_v.float())
        # node_indicator=True 时 protein_atom_emb 输出 hidden_dim-1 宽（vendor ctor
        # molopt_score_model.py:275-281 emb_dim = hidden_dim-1），须补蛋白指示列
        # （=0，蛋白侧语义）到 hidden_dim——与 vendor forward 构造 h_protein 的
        # molopt_score_model.py:336-338 逐列对齐，使 pocket_encoder（EnBaseLayer
        # 节点宽=hidden_dim）吃到与 refine_net 完全相同的蛋白节点特征。
        if self.config.node_indicator:
            h = torch.cat([h, torch.zeros(len(h), 1).to(h)], -1)
        num_graphs = int(batch_protein.max().item()) + 1
        mask_ligand = torch.zeros(len(h), dtype=torch.bool, device=h.device)
        out = self.pocket_encoder(h, protein_pos, mask_ligand, batch_protein)
        return scatter_mean(out["h"], batch_protein, dim=0, dim_size=num_graphs)

    def _make_condition(self, e_pocket, e_neg):
        """v2/v3/v4_b1: c = MLP(e_pocket − e_neg)（差分编码）；v1: c = MLP([e+; e−])。
        naive（臂 C）时 c = e_pocket 原样（P2 §4）。"""
        if self.condition_mode != "contrastive":
            return e_pocket
        if self.condition_version >= 2:
            return self.cond_mlp(e_pocket - e_neg)
        return self.cond_mlp(torch.cat([e_pocket, e_neg], dim=-1))

    def _family_condition(self, family_idx, ref):
        """家族 idx → 条件加法向量 (B, hidden_dim)；family_idx=None → 零向量。

        兼容 python int / list / 0 维或 1 维 LongTensor（PyG Batch 对逐图标量
        的 collate 两种形态都可能给出）；统一转 (B,) long 并搬到 ref 的设备。
        """
        B = ref.size(0)
        if family_idx is None:
            return ref.new_zeros(B, self.hidden_dim)
        if torch.is_tensor(family_idx):
            fam = family_idx.to(device=ref.device, dtype=torch.long).view(-1)
        else:
            fam = torch.as_tensor(list(family_idx) if not isinstance(family_idx, int)
                                  else [family_idx], dtype=torch.long, device=ref.device)
        assert fam.numel() == B, \
            f"family_idx 需每图一个（B={B}），实得 shape={tuple(fam.shape)}"
        assert int(fam.min().item()) >= 0 and int(fam.max().item()) < self.n_family, \
            f"family_idx 越界 [0, {self.n_family}): [{int(fam.min().item())}, {int(fam.max().item())}]"
        return self.family_emb(fam)

    def _center_neg_pos(self, neg_protein_pos, batch_neg):
        """负口袋坐标去质心（与主侧 center_pos(mode='protein') 语义对齐）。"""
        offset = scatter_mean(neg_protein_pos, batch_neg, dim=0)
        return neg_protein_pos - offset[batch_neg]

    # ------------------------------------------------------------------
    # v3：负上下文节点构造（设计记录 §1；v4_b1 不启用，路径原样保留）
    # ------------------------------------------------------------------

    def _neg_context_nodes(self, neg_protein_pos, neg_protein_v, batch_neg):
        """负口袋 → 图上下文节点（v3 核心，训练/采样同一代码路径）。

        步骤：核心截断（每图距质心最近 max_atoms 个，v3_context.select_core_nodes，
        确定性、单一真源）→ 独立嵌入 neg_context_emb + node_indicator=-1 标记
        → 坐标 = 去质心 + 规范偏移 offset·x̂（neg_context_positions，幂等）。

        返回 dict：h（节点特征，hidden_dim）、pos（上下文坐标）、batch、
        pos_intrinsic（去质心未偏移——喂 pocket_encoder 的 e_neg 用）、
        v/batch 的截断后版本（e_neg 编码复用）。
        """
        neg_v = neg_protein_v.float()
        num_graphs = int(batch_neg.max().item()) + 1
        keep = select_core_nodes(neg_protein_pos, batch_neg, num_graphs,
                                 self.neg_max_atoms)
        pos_t = neg_protein_pos[keep]
        v_t = neg_v[keep]
        batch_t = batch_neg[keep]
        h = self.neg_context_emb(v_t)
        if self.config.node_indicator:
            h = torch.cat([h, -torch.ones(len(h), 1).to(h)], -1)  # 第三态标记
        pos_ctx = neg_context_positions(pos_t, batch_t, num_graphs, self.neg_offset)
        pos_intrinsic = center_per_graph(pos_t, batch_t, num_graphs)
        return {"h": h, "pos": pos_ctx, "batch": batch_t,
                "pos_intrinsic": pos_intrinsic, "v": v_t, "batch_enc": batch_t}

    # ------------------------------------------------------------------
    # forward：重写自 vendor molopt_score_model.py:313-368
    # （vendor 无现成条件向量通道；注入点 = ligand_atom_emb 之后、
    #   compose_context 之前，见文件头注释第 2 条）
    # ------------------------------------------------------------------

    def forward(self, protein_pos, protein_v, batch_protein,
                init_ligand_pos, init_ligand_v, batch_ligand,
                time_step=None, return_all=False, fix_x=False,
                neg_protein_pos=None, neg_protein_v=None, batch_neg=None,
                family_idx=None):

        batch_size = batch_protein.max().item() + 1
        init_ligand_v = F.one_hot(init_ligand_v, self.num_classes).float()
        # time embedding（vendor L319-331 原样）
        if self.time_emb_dim > 0:
            if self.time_emb_mode == "simple":
                input_ligand_feat = torch.cat([
                    init_ligand_v,
                    (time_step / self.num_timesteps)[batch_ligand].unsqueeze(-1)
                ], -1)
            elif self.time_emb_mode == "sin":
                time_feat = self.time_emb(time_step)
                input_ligand_feat = torch.cat([init_ligand_v, time_feat], -1)
            else:
                raise NotImplementedError
        else:
            input_ligand_feat = init_ligand_v

        h_protein = self.protein_atom_emb(protein_v)
        init_ligand_h = self.ligand_atom_emb(input_ligand_feat)

        # ==== FGFR2 对比条件注入（本包核心改造，P2 §4） ====
        e_pocket = self._encode_pocket(protein_pos, protein_v, batch_protein)
        neg_ctx = None
        if self.condition_mode == "contrastive":
            if neg_protein_pos is None or neg_protein_v is None or batch_neg is None:
                raise ValueError(
                    "condition.mode=contrastive 需要 neg_protein_pos/neg_protein_v/batch_neg"
                    "（训练与采样侧均须提供负口袋）")
            if self.condition_version == 3:
                # v3：负口袋原子进图上下文（核心截断 + 独立标记 + 规范偏移）；
                # e_neg 用同一核心子集的本征（去质心未偏移）坐标编码
                neg_ctx = self._neg_context_nodes(
                    neg_protein_pos, neg_protein_v, batch_neg)
                e_neg = self._encode_pocket(neg_ctx["pos_intrinsic"],
                                            neg_ctx["v"], neg_ctx["batch_enc"])
            else:
                e_neg = self._encode_pocket(neg_protein_pos, neg_protein_v, batch_neg)
        else:
            e_neg = torch.zeros_like(e_pocket)  # naive（臂 C）：负分支不参与
        c = self._make_condition(e_pocket, e_neg)
        if self.condition_version == 4 and self.condition_mode == "contrastive":
            # v4_b1：显式家族条件加法注入（进 FiLM 前的 c 上；零初始化 → 起步恒等；
            # naive 路径不加——臂 C 可比性保持，与 v2 naive 逐位一致）
            c = c + self._family_condition(family_idx, e_pocket)
        if self.condition_version >= 2:
            # v2/v3/v4_b1 FiLM 注入：零初始化 γ/β → 初始恒等；可学习逐维 scale+shift
            init_ligand_h = init_ligand_h * (1.0 + self.film_gamma(c)[batch_ligand]) \
                + self.film_beta(c)[batch_ligand]
        else:
            # v1 加性偏置（事后分析：太弱，被主干绕过——保留仅为旧 ckpt 兼容）
            init_ligand_h = init_ligand_h + self.cond_bias(c)[batch_ligand]
        # ==== 注入结束 ====

        if self.config.node_indicator:
            h_protein = torch.cat([h_protein, torch.zeros(len(h_protein), 1).to(h_protein)], -1)
            init_ligand_h = torch.cat([init_ligand_h, torch.ones(len(init_ligand_h), 1).to(h_protein)], -1)

        if neg_ctx is not None:
            # v3：三组组图（ctx = protein ⊕ neg，mask_ligand 只标配体——负原子与蛋白
            # 同属上下文：坐标不更新、不参与去噪目标，vendor 层的 x 更新天然乘 mask）
            h_all, pos_all, batch_all, mask_ligand = compose_context_triple(
                h_protein=h_protein,
                h_neg=neg_ctx["h"],
                h_ligand=init_ligand_h,
                pos_protein=protein_pos,
                pos_neg=neg_ctx["pos"],
                pos_ligand=init_ligand_pos,
                batch_protein=batch_protein,
                batch_neg=neg_ctx["batch"],
                batch_ligand=batch_ligand,
            )
        else:
            h_all, pos_all, batch_all, mask_ligand = compose_context(
                h_protein=h_protein,
                h_ligand=init_ligand_h,
                pos_protein=protein_pos,
                pos_ligand=init_ligand_pos,
                batch_protein=batch_protein,
                batch_ligand=batch_ligand,
            )

        outputs = self.refine_net(h_all, pos_all, mask_ligand, batch_all,
                                  return_all=return_all, fix_x=fix_x)
        final_pos, final_h = outputs["x"], outputs["h"]
        final_ligand_pos, final_ligand_h = final_pos[mask_ligand], final_h[mask_ligand]
        final_ligand_v = self.v_inference(final_ligand_h)

        preds = {
            "pred_ligand_pos": final_ligand_pos,
            "pred_ligand_v": final_ligand_v,
            "final_h": final_h,
            "final_ligand_h": final_ligand_h,
            "e_pocket": e_pocket,
            "e_neg": e_neg,
            "condition": c,
        }
        if return_all:
            final_all_pos, final_all_h = outputs["all_x"], outputs["all_h"]
            final_all_ligand_pos = [pos[mask_ligand] for pos in final_all_pos]
            final_all_ligand_v = [self.v_inference(h[mask_ligand]) for h in final_all_h]
            preds.update({
                "layer_pred_ligand_pos": final_all_ligand_pos,
                "layer_pred_ligand_v": final_all_ligand_v,
            })
        return preds

    # ------------------------------------------------------------------
    # get_diffusion_loss：重写自 vendor molopt_score_model.py:485-563
    # （增加 neg/family 透传 + 能量头对比损失；pos/v 损失计算与 vendor 逐行一致）
    # ------------------------------------------------------------------

    def get_diffusion_loss(self, protein_pos, protein_v, batch_protein,
                           ligand_pos, ligand_v, batch_ligand, time_step=None,
                           neg_protein_pos=None, neg_protein_v=None, batch_neg=None,
                           family_idx=None):

        num_graphs = batch_protein.max().item() + 1
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode=self.center_pos_mode)
        if self.condition_mode == "contrastive":
            assert neg_protein_pos is not None and batch_neg is not None
            neg_protein_pos = self._center_neg_pos(neg_protein_pos, batch_neg)

        # 1. sample noise levels（vendor L492-496 原样）
        if time_step is None:
            time_step, pt = self.sample_time(num_graphs, protein_pos.device, self.sample_time_method)
        else:
            pt = torch.ones_like(time_step).float() / self.num_timesteps
        a = self.alphas_cumprod.index_select(0, time_step)

        # 2. perturb pos and v（vendor L499-507 原样）
        a_pos = a[batch_ligand].unsqueeze(-1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(
            log_ligand_v0, time_step, batch_ligand)

        # 3. forward-pass NN（vendor L509-519 + neg/family 透传）
        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,
            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step,
            neg_protein_pos=neg_protein_pos,
            neg_protein_v=neg_protein_v,
            batch_neg=batch_neg,
            family_idx=family_idx,
        )

        pred_ligand_pos, pred_ligand_v = preds["pred_ligand_pos"], preds["pred_ligand_v"]
        pred_pos_noise = pred_ligand_pos - ligand_pos_perturbed
        if self.model_mean_type == "noise":
            pos0_from_e = self._predict_x0_from_eps(
                xt=ligand_pos_perturbed, eps=pred_pos_noise, t=time_step, batch=batch_ligand)
            pos_model_mean = self.q_pos_posterior(
                x0=pos0_from_e, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        elif self.model_mean_type == "C0":
            pos_model_mean = self.q_pos_posterior(
                x0=pred_ligand_pos, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        else:
            raise ValueError

        # atom pos loss（vendor L536-543 原样）
        if self.model_mean_type == "C0":
            target, pred = ligand_pos, pred_ligand_pos
        elif self.model_mean_type == "noise":
            target, pred = pos_noise, pred_pos_noise
        else:
            raise ValueError
        loss_pos = scatter_mean(((pred - target) ** 2).sum(-1), batch_ligand, dim=0)
        loss_pos = torch.mean(loss_pos)

        # atom type loss（vendor L546-551 原样）
        log_ligand_v_recon = F.log_softmax(pred_ligand_v, dim=-1)
        log_v_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_vt, time_step, batch_ligand)
        log_v_true_prob = self.q_v_posterior(log_ligand_v0, log_ligand_vt, time_step, batch_ligand)
        kl_v = self.compute_v_Lt(log_v_model_prob=log_v_model_prob, log_v0=log_ligand_v0,
                                 log_v_true_prob=log_v_true_prob, t=time_step, batch=batch_ligand)
        loss_v = torch.mean(kl_v)
        loss = loss_pos + loss_v * self.loss_v_weight

        # ==== 对比损失（v2/v3/v4_b1：负条件置换 InfoNCE；v1：铰链，仅兼容） ====
        # v4_b1 对称注入：家族标签属于正口袋、跨候选恒定 → z_pos 的 c 与 z_neg
        # 候选列的 c_neg 都加 family_emb，候选间仍只有 e− 变化（InfoNCE 语义与
        # v2 严格一致，不引入"认家族"捷径通道——v1 失效模式防线不放松）
        if self.condition_mode == "contrastive" and self.condition_version >= 2:
            ligand_embed = scatter_mean(preds["final_ligand_h"], batch_ligand, dim=0,
                                        dim_size=num_graphs)
            e_p, e_n = preds["e_pocket"], preds["e_neg"]
            z_pos = self.energy_head(preds["condition"], ligand_embed)
            B = e_p.size(0)
            K = min(self.infonce_k, B - 1)
            if K > 0:
                # 置换负条件：e− 的随机循环移位族 (idx+off)%B，off ∈ [1,B-1] 互异
                # → 每列必无不动点（off≠0）、列间互异（off 互异 mod B），
                # 且 B=K+1 时恰取"其余全部样本"（roll(derangement) 无法保证
                # 无不动点——已修正）
                idx = torch.arange(B, device=e_p.device)
                offs = torch.arange(1, B, device=e_p.device)
                offsets = offs[torch.randperm(B - 1, device=e_p.device)[:K]]
                z_neg_cols = []
                for off in offsets.tolist():
                    e_nk = e_n[(idx + off) % B]
                    c_neg = self.cond_mlp(e_p - e_nk)
                    if self.condition_version == 4:
                        c_neg = c_neg + self._family_condition(family_idx, e_p)
                    z_neg_cols.append(self.energy_head(c_neg, ligand_embed))
                z_negs = torch.stack(z_neg_cols, dim=1)  # (B, K)
            else:
                z_negs = e_p.new_zeros(B, 0)
            loss_neg = infonce_permutation_loss(z_pos, z_negs, tau=self.infonce_tau,
                                                margin_cap=self.infonce_margin_cap,
                                                z_l2=self.infonce_z_l2)
            acc_neg = infonce_accuracy(z_pos, z_negs)
            z_neg = z_negs.mean(dim=1) if z_negs.numel() else z_pos
        elif self.condition_mode == "contrastive":
            ligand_embed = scatter_mean(preds["final_ligand_h"], batch_ligand, dim=0,
                                        dim_size=num_graphs)
            z_pos = self.energy_head(preds["condition"], ligand_embed)
            # 条件对换：e− 当正、e+ 当负
            c_swapped = self.cond_mlp(torch.cat([preds["e_neg"], preds["e_pocket"]], dim=-1))
            z_neg = self.energy_head(c_swapped, ligand_embed)
            loss_neg = contrastive_margin_loss(z_pos, z_neg, margin=self.margin)
            acc_neg = z_pos.new_zeros(())
        else:
            z_pos = torch.zeros((), device=loss.device)
            z_neg = torch.zeros((), device=loss.device)
            loss_neg = torch.zeros((), device=loss.device)
            acc_neg = torch.zeros((), device=loss.device)

        return {
            "loss_pos": loss_pos,
            "loss_v": loss_v,
            "loss": loss,
            "loss_neg": loss_neg,
            "z_pos": z_pos,
            "z_neg": z_neg,
            "acc_neg": acc_neg.detach(),
            "x0": ligand_pos,
            "pred_ligand_pos": pred_ligand_pos,
            "pred_ligand_v": pred_ligand_v,
            "pred_pos_noise": pred_pos_noise,
            "ligand_v_recon": F.softmax(pred_ligand_v, dim=-1),
        }

    # ------------------------------------------------------------------
    # sample_diffusion：重写自 vendor molopt_score_model.py:633-703
    # （增加 neg/family 透传与去质心；采样循环体与 vendor 逐行一致）
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample_diffusion(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=None, center_pos_mode=None, pos_only=False,
                         neg_protein_pos=None, neg_protein_v=None, batch_neg=None,
                         family_idx=None):

        if num_steps is None:
            num_steps = self.num_timesteps
        num_graphs = batch_protein.max().item() + 1

        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        if self.condition_mode == "contrastive":
            assert neg_protein_pos is not None and batch_neg is not None
            neg_protein_pos = self._center_neg_pos(neg_protein_pos, batch_neg)

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        for i in tqdm(time_seq, desc="sampling", total=len(time_seq)):
            t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long,
                           device=protein_pos.device)
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,
                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t,
                neg_protein_pos=neg_protein_pos,
                neg_protein_v=neg_protein_v,
                batch_neg=batch_neg,
                family_idx=family_idx,
            )
            if self.model_mean_type == "noise":
                pred_pos_noise = preds["pred_ligand_pos"] - ligand_pos
                pos0_from_e = self._predict_x0_from_eps(
                    xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
                v0_from_e = preds["pred_ligand_v"]
            elif self.model_mean_type == "C0":
                pos0_from_e = preds["pred_ligand_pos"]
                v0_from_e = preds["pred_ligand_v"]
            else:
                raise ValueError

            pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=ligand_pos, t=t, batch=batch_ligand)
            pos_log_variance = self.posterior_logvar[t][batch_ligand].unsqueeze(-1)
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            ligand_pos_next = pos_model_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * \
                torch.randn_like(ligand_pos)
            ligand_pos = ligand_pos_next

            if not pos_only:
                log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
                log_ligand_v = index_to_log_onehot(ligand_v, self.num_classes)
                log_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
                ligand_v_next = log_sample_categorical(log_model_prob)

                v0_pred_traj.append(log_ligand_v_recon.clone().cpu())
                vt_pred_traj.append(log_model_prob.clone().cpu())
                ligand_v = ligand_v_next

            ori_ligand_pos = ligand_pos + offset[batch_ligand]
            pos_traj.append(ori_ligand_pos.clone().cpu())
            v_traj.append(ligand_v.clone().cpu())

        ligand_pos = ligand_pos + offset[batch_ligand]
        return {
            "pos": ligand_pos,
            "v": ligand_v,
            "pos_traj": pos_traj,
            "v_traj": v_traj,
            "v0_traj": v0_pred_traj,
            "vt_traj": vt_pred_traj,
        }


# ======================================================================
# v4_b1 旋钮连通性诊断（B1 快速验证关键监控——检验家族条件通道是否真正连通）
# ======================================================================

def family_knob_probe(model, protein_pos, protein_v, batch_protein,
                      ligand_pos, ligand_v, batch_ligand,
                      neg_pos, neg_v, batch_neg, family_idx,
                      time_step=None, seed=20261004):
    """同批次真实 family_idx vs 置换 family_idx 的前向输出散度（mean‖Δx̂₀‖，Å）。

    与 v3_context.knob_connectivity_probe 同构（fork_rng + 固定 seed + C0 口径），
    置换对象从负口袋换成家族标签本身——v4_b1 家族分支若被去噪主干绕过
    （v1/v2/v3 失效模式），散度恒 0；分支接通则随训练显著增长。快速验证判据与 v3
    旋钮同刻度：末值 >5×首值且 >0.1Å。要求 B>=2；家族标签全同 → 置换平凡，
    返回 degenerate_families=True（跳过判读，不误报 0）。
    """
    num_graphs = int(batch_protein.max().item()) + 1
    assert num_graphs >= 2, "family knob probe 需要 batch>=2（置换无意义）"
    fam = (family_idx if torch.is_tensor(family_idx)
           else torch.as_tensor(list(family_idx), dtype=torch.long)).view(-1)
    assert fam.numel() == num_graphs, (fam.numel(), num_graphs)
    rolled = fam[(torch.arange(num_graphs) + 1) % num_graphs]
    if torch.equal(fam, rolled):
        return {"knob_div": 0.0, "knob_div_max": 0.0, "num_graphs": num_graphs,
                "degenerate_families": True}
    device = protein_pos.device
    if time_step is None:
        time_step = torch.full((num_graphs,), model.num_timesteps // 2,
                               dtype=torch.long, device=device)

    neg_kwargs = {}
    if model.condition_mode == "contrastive":
        neg_kwargs = dict(neg_protein_pos=neg_pos, neg_protein_v=neg_v, batch_neg=batch_neg)

    with torch.no_grad(), torch.random.fork_rng():
        # 主侧按 protein 质心对齐（与训练口径一致）
        centroid = scatter_mean_pure(protein_pos, batch_protein, num_graphs)
        p_pos = protein_pos - centroid[batch_protein]
        l_pos = ligand_pos - centroid[batch_ligand]

        torch.manual_seed(seed)
        a = model.alphas_cumprod.index_select(0, time_step)[batch_ligand].unsqueeze(-1)
        eps = torch.randn_like(l_pos)
        x_t = a.sqrt() * l_pos + (1.0 - a).sqrt() * eps
        log_v0 = torch.log(F.one_hot(ligand_v, model.num_classes).float().clamp(min=1e-30))
        v_t, _ = model.q_v_sample(log_v0, time_step, batch_ligand)

        torch.manual_seed(seed + 1)
        preds_a = model(protein_pos=p_pos, protein_v=protein_v,
                        batch_protein=batch_protein,
                        init_ligand_pos=x_t, init_ligand_v=v_t,
                        batch_ligand=batch_ligand, time_step=time_step,
                        family_idx=fam, **neg_kwargs)
        torch.manual_seed(seed + 1)
        preds_b = model(protein_pos=p_pos, protein_v=protein_v,
                        batch_protein=batch_protein,
                        init_ligand_pos=x_t, init_ligand_v=v_t,
                        batch_ligand=batch_ligand, time_step=time_step,
                        family_idx=rolled, **neg_kwargs)

    div = (preds_a["pred_ligand_pos"] - preds_b["pred_ligand_pos"]).norm(dim=-1)
    return {
        "knob_div": float(div.mean()),
        "knob_div_max": float(div.max()),
        "num_graphs": num_graphs,
        "degenerate_families": False,
    }
