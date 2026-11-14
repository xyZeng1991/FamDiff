# fgfr2_model/scripts/test_v4_cpu.py  →  test_v4_cpu.py
#
# STATUS (v4_b1, 2026-10-04)
# works: 2026-10-04 本地 Mac(torch 2.1.x CPU) 通过——[1] 家族口径（含门禁脚本本地
#   副本一致性）、[2] v2/v4_b1 恒等起步逐位一致（None 与给定 family 双路）、
#   [3] 扰动后家族连通（输出变化/梯度到达 family_emb/采样受影响）、[4] 家族旋钮
#   探针连通 vs 旁路区分、[5] FamilyAnnotationTable join/兜底/计数、
#   [6] sanity 置换非平凡性（含全同数组拒绝）、[7] warm-start 键集合断言（真实
#   小模型 + 伪造 vendor sd 三种破坏注入 + main() 全 round-trip 装载/回读）、
#   [8] 门禁汇总纯逻辑（positional/slot 双语义、FGFR=0 FAIL / >0 PASS）、
#   [9] v4_b1 yml 关键字段
# known issues: Mac 无 torch_scatter/torch_geometric/rdkit/easydict/lmdb——本测试
#   对缺失模块装纯 torch/桩替身（torch_scatter 为真实语义实现、torch_geometric.nn
#   桩触发 vendor 自带的 pure_graph 回退）；绝对数值与集群 GPU 核对由远端
#   pretest 门禁，本测试只断言内部一致性（对照双方走同一实现）
# unverified assumptions: 无
#
# 用途：B1（v4_b1 = v2 + 显式家族标签条件）纯 CPU 单测。任何 torch 环境可跑：
#   python test_v4_cpu.py [repo root] [B1 code dir]
#   默认 repo 根 = env FGFR2_REPO_ROOT 或 .；
#   默认代码目录 = 本脚本所在目录。

import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent)
REPO_ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else
                 os.environ.get("FGFR2_REPO_ROOT",
                                "."))
assert (REPO_ROOT / "fgfr2_model" / "__init__.py").exists(), \
    f"repo 根目录无效（需含 fgfr2_model/）: {REPO_ROOT}——用法: python test_v4_cpu.py <repo>"
sys.path.insert(0, str(REPO_ROOT))


# ============================================================================
# [0] 依赖替身：仅当真实模块缺失时安装（有真模块的环境一律用真模块）
#     torch_scatter = 真实语义的纯 torch 实现（本测试只断言内部一致性）
#     torch_geometric.nn = 抛 ImportError 的桩 → 触发 vendor pure_graph 回退
#     rdkit / easydict / lmdb = 最小桩（本测试不触达其真实逻辑）
# ============================================================================

class _EasyDictShim(dict):
    """easydict 替身（模块级定义——需可被 torch.save pickle）。"""

    def __init__(self, d=None, **kw):
        super().__init__()
        for k, v in dict(d or {}, **kw).items():
            self[k] = v

    def __setitem__(self, key, value):
        if isinstance(value, dict) and not isinstance(value, _EasyDictShim):
            value = _EasyDictShim(value)
        elif isinstance(value, (list, tuple)):
            value = type(value)(_EasyDictShim(v) if isinstance(v, dict) else v
                                for v in value)
        super().__setitem__(key, value)

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value


def _install_shims():
    def has(mod):
        try:
            __import__(mod)
            return True
        except ImportError:
            return False

    if not has("torch_scatter"):
        def scatter_sum(src, index, dim=0, dim_size=None, out=None):
            if dim != 0:  # vendor/本包仅用 dim=0；通用场景经转置兜底
                return _scatter_sum0(src.transpose(0, dim),
                                     index if index.dim() == 1 else index.transpose(0, dim),
                                     dim_size).transpose(0, dim)
            return _scatter_sum0(src, index, dim_size)

        def _scatter_sum0(src, index, dim_size):
            idx = index.view(-1).to(src.device)
            n = dim_size if dim_size is not None else \
                (int(idx.max().item()) + 1 if idx.numel() else 0)
            out = src.new_zeros((n,) + tuple(src.shape[1:]))
            if src.dim() > 1:
                idx = idx.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
            return out.scatter_add_(0, idx, src)

        def scatter_mean(src, index, dim=0, dim_size=None, out=None):
            idx = index.view(-1)
            n = dim_size if dim_size is not None else \
                (int(idx.max().item()) + 1 if idx.numel() else 0)
            s = _scatter_sum0(src, index, n)
            cnt = torch.bincount(idx, minlength=n).clamp(min=1).to(src.dtype)
            shape = (n,) + (1,) * (src.dim() - 1)
            return s / cnt.view(shape)

        def scatter_softmax(src, index, dim=0, dim_size=None):
            assert dim == 0
            squeeze = src.dim() == 1
            src2 = src.unsqueeze(-1) if squeeze else src
            idx = index.view(-1)
            n = dim_size if dim_size is not None else \
                (int(idx.max().item()) + 1 if idx.numel() else 0)
            eidx = idx.view(-1, *([1] * (src2.dim() - 1))).expand_as(src2)
            mx = src2.new_full((n,) + tuple(src2.shape[1:]), float("-inf"))
            mx.scatter_reduce_(0, eidx, src2, reduce="amax", include_self=True)
            ex = (src2 - mx.gather(0, eidx)).exp()
            denom = _scatter_sum0(ex, index, n)
            out = ex / denom.gather(0, eidx).clamp(min=1e-20)
            return out.squeeze(-1) if squeeze else out

        def scatter(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
            if reduce == "sum":
                return scatter_sum(src, index, dim=dim, dim_size=dim_size, out=out)
            if reduce == "mean":
                return scatter_mean(src, index, dim=dim, dim_size=dim_size, out=out)
            raise NotImplementedError(f"torch_scatter shim reduce={reduce}")

        ts = types.ModuleType("torch_scatter")
        ts.scatter_sum = scatter_sum
        ts.scatter_mean = scatter_mean
        ts.scatter_softmax = scatter_softmax
        ts.scatter = scatter
        sys.modules["torch_scatter"] = ts

    if not has("torch_geometric"):
        def _absent(*a, **k):
            raise ImportError("torch_geometric backend absent (CPU test shim)")

        tg = types.ModuleType("torch_geometric")
        tgnn = types.ModuleType("torch_geometric.nn")
        tgnn.knn_graph = _absent          # 触发 vendor _safe_knn_graph 的 pure 回退
        tgnn.radius_graph = _absent
        tg.nn = tgnn
        tgdata = types.ModuleType("torch_geometric.data")

        class _Stub:  # Data/Batch：本测试不触达（触达即炸，防静默假通过）
            def __init__(self, *a, **k):
                raise RuntimeError("torch_geometric.data stub (CPU test)")

        tgdata.Data = _Stub
        tgdata.Batch = _Stub
        tg.data = tgdata
        tgloader = types.ModuleType("torch_geometric.loader")
        tgloader.DataLoader = _Stub
        tg.loader = tgloader
        sys.modules["torch_geometric"] = tg
        sys.modules["torch_geometric.nn"] = tgnn
        sys.modules["torch_geometric.data"] = tgdata
        sys.modules["torch_geometric.loader"] = tgloader

    if not has("rdkit"):
        rdkit = types.ModuleType("rdkit")
        chem = types.ModuleType("rdkit.Chem")
        rdchem = types.ModuleType("rdkit.Chem.rdchem")
        # utils/data.py 模块级消费 BondType.UNSPECIFIED/SINGLE/...（值不参与本测试）
        def _enum_stub(names):
            cls = type("StubEnum", (), {})
            for n in names:
                setattr(cls, n, n.lower())
            cls.values = [getattr(cls, n) for n in names]
            cls.names = {n: getattr(cls, n) for n in names}  # BondType.names 键值映射
            return cls

        rdchem.BondType = _enum_stub(["UNSPECIFIED", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"])
        rdchem.HybridizationType = _enum_stub(
            ["S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "UNSPECIFIED"])
        chem.rdchem = rdchem
        chemfeat = types.ModuleType("rdkit.Chem.ChemicalFeatures")
        chem.ChemicalFeatures = chemfeat
        rdkit.Chem = chem
        rdkit.RDConfig = types.SimpleNamespace(RDDataDir="/tmp")
        sys.modules["rdkit"] = rdkit
        sys.modules["rdkit.Chem"] = chem
        sys.modules["rdkit.Chem.rdchem"] = rdchem
        sys.modules["rdkit.Chem.ChemicalFeatures"] = chemfeat

    if not has("easydict"):
        ed = types.ModuleType("easydict")
        ed.EasyDict = _EasyDictShim
        sys.modules["easydict"] = ed

    if not has("lmdb"):
        lm = types.ModuleType("lmdb")

        def _no_lmdb(*a, **k):
            raise RuntimeError("lmdb stub (CPU test)——负池路径不应被触达")

        lm.open = _no_lmdb
        sys.modules["lmdb"] = lm


_install_shims()
import fgfr2_model  # noqa: E402  (repo 根已入 sys.path；__init__ 纯 sys.path 引导)
from fgfr2_model import ensure_vendor_on_path  # noqa: E402

ensure_vendor_on_path()


def _load_as(name, path):
    """把平铺交付文件以包内名字装载（其 `from fgfr2_model...` 导入按包解析）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cm = _load_as("fgfr2_model.contrastive_model_v4b1", CODE_DIR / "contrastive_model_v4b1.py")
ds_mod = _load_as("fgfr2_model.triple_dataset_v4b1", CODE_DIR / "triple_dataset_v4b1.py")
warm = _load_as("warm_start_from_vendor", CODE_DIR / "warm_start_from_vendor.py")
gate = _load_as("check_fgfr_train_support", CODE_DIR / "check_fgfr_train_support.py")
sanity = _load_as("sanity_permutation_test_b1", CODE_DIR / "sanity_permutation_test_b1.py")

torch.manual_seed(2021)

# ---- 合成 batch（B=4；蛋白 9/12/7/10、neg 8/6/9/5、配体 6/8/5/7；num_classes=5） ----
B = 4
NP, NN, NL = [9, 12, 7, 10], [8, 6, 9, 5], [6, 8, 5, 7]
batch_p = torch.repeat_interleave(torch.arange(B), torch.tensor(NP))
batch_n = torch.repeat_interleave(torch.arange(B), torch.tensor(NN))
batch_l = torch.repeat_interleave(torch.arange(B), torch.tensor(NL))
pos_p = torch.randn(batch_p.numel(), 3) * 8.0
pos_n = torch.randn(batch_n.numel(), 3) * 6.0
pos_l = torch.randn(batch_l.numel(), 3) * 2.0
v_p = torch.rand(batch_p.numel(), 27)
v_n = torch.rand(batch_n.numel(), 27)
v_l = torch.randint(0, 5, (batch_l.numel(),))
FAM = torch.tensor([0, 1, 2, 3])          # fgfr1/fgfr2/fgfr3/fgfr4
FAM_SWAP = torch.tensor([3, 2, 1, 0])


def make_model(version, seed=2021):
    """小尺寸 v4b1 ContrastiveScoreModel（uni_o2 hidden=32；同 seed 下 v2/v4 共享
    参数逐位相同——family_emb 零初始化不消耗 RNG，构造序见 ctor 注释）。"""
    cfg = types.SimpleNamespace(**{
        "model_mean_type": "C0", "loss_v_weight": 100.0,
        "sample_time_method": "symmetric",
        "beta_schedule": "sigmoid", "beta_start": 1e-7, "beta_end": 2e-3,
        "num_diffusion_timesteps": 100,
        "v_beta_schedule": "cosine", "v_beta_s": 0.01,
        "center_pos_mode": "protein", "node_indicator": True,
        "time_emb_dim": 0, "time_emb_mode": "simple",
        "hidden_dim": 32, "model_type": "uni_o2",
        "num_blocks": 1, "num_layers": 2, "n_heads": 4,
        "knn": 6, "edge_feat_dim": 4, "num_r_gaussian": 20,
        "num_node_types": 8, "act_fn": "relu", "norm": True,
        "cutoff_mode": "knn", "ew_net_type": "global",
        "num_x2h": 1, "num_h2x": 1, "r_max": 10.0,
        "x2h_out_fc": False, "sync_twoup": False,
        "pocket_encoder": {"num_layers": 1, "hidden_dim": 32, "k": 6,
                           "edge_feat_dim": 4, "num_r_gaussian": 20,
                           "act_fn": "relu", "norm": True},
    })
    cond = {"mode": "contrastive", "version": version,
            "infonce_k": 3, "infonce_tau": 1.0}
    torch.manual_seed(seed)
    m = cm.ContrastiveScoreModel(
        cfg, protein_atom_feature_dim=27, ligand_atom_feature_dim=5,
        condition_config=cond)
    m.eval()
    return m


def fwd(model, family_idx="OMIT"):
    kw = {} if family_idx == "OMIT" else {"family_idx": family_idx}
    with torch.no_grad():
        return model(protein_pos=pos_p, protein_v=v_p, batch_protein=batch_p,
                     init_ligand_pos=pos_l, init_ligand_v=v_l, batch_ligand=batch_l,
                     neg_protein_pos=pos_n, neg_protein_v=v_n, batch_neg=batch_n, **kw)


# ============================================================================
# [1] 家族口径：映射/别名/兜底 + 门禁脚本本地副本一致性
# ============================================================================
assert cm.N_FAMILY == 8 and cm.UNKNOWN_FAMILY_IDX == 7
assert cm.FAMILY_NAMES == ("fgfr1", "fgfr2", "fgfr3", "fgfr4",
                           "other_rtk", "non_rtk_kinase", "non_kinase", "unknown")
cases = {"FGFR1": 0, "fgfr2": 1, "FgFr3": 2, "f4": 3, "Other_RTK": 4,
         "non_rtk_kinase": 5, "non_kinase": 6, "": 7, "ambiguous": 7,
         "no_mapping": 7, "nan": 7, "unknown": 7, "totally_bogus": 7}
for label, want in cases.items():
    got = cm.family_label_to_idx(label)
    assert got == want, (label, got, want)
for i, name in enumerate(cm.FAMILY_NAMES):
    assert cm.family_idx_to_name(i) == name
# 门禁脚本本地副本与模型单一真源一致（防两处漂移）
assert gate.FAMILY_NAMES == cm.FAMILY_NAMES and gate.N_FAMILY == cm.N_FAMILY
for label, want in cases.items():
    assert gate._family_label_to_idx(label) == cm.family_label_to_idx(label), label
print("[1] family mapping OK (8 classes, aliases, unknown fallback; gate copy consistent)")

# ============================================================================
# [2] 恒等起步：v2 vs v4_b1 逐位一致（family=None 与给定 family 双路）
# ============================================================================
m_v2, m_v4 = make_model(2), make_model(4)
assert float(m_v4.family_emb.weight.detach().abs().sum()) == 0.0, "family_emb 必须零初始化"
p2 = fwd(m_v2)
p4_none = fwd(m_v4, None)
p4_fam = fwd(m_v4, FAM)
p4_swap = fwd(m_v4, FAM_SWAP)
for key in ("pred_ligand_pos", "pred_ligand_v", "condition", "e_pocket", "e_neg"):
    assert torch.equal(p2[key], p4_none[key]), f"v2 vs v4(None) 不一致: {key}"
    assert torch.equal(p2[key], p4_fam[key]), f"v2 vs v4(family) 零初始化下不一致: {key}"
    assert torch.equal(p2[key], p4_swap[key]), f"零初始化下换家族不应改变输出: {key}"
# 共享分支构造序断言（同 seed 逐位相同——后续断言的前提）
sd2, sd4 = m_v2.state_dict(), m_v4.state_dict()
probe_keys = ["protein_atom_emb.weight", "film_gamma.weight", "film_beta.weight"]
for prefix in ("refine_net.", "pocket_encoder.", "cond_mlp.", "energy_head."):
    probe_keys += [k for k in sd2 if k.startswith(prefix)][:2]
for k in probe_keys:
    assert torch.equal(sd2[k], sd4[k]), k
print("[2] identity-at-init OK (v4(None)/v4(family) bitwise == v2; zero family_emb)")

# ============================================================================
# [3] 扰动后家族连通：输出分化、梯度到达 family_emb、None 不触达
#     注意：warm-start 态 FiLM γ/β=0 → c 的变化暂不影响去噪输出（v2 恒等起步
#     设计的固有性质）；此处同时扰动 FiLM 以验证家族→FiLM→主干的接线本身。
# ============================================================================
with torch.no_grad():
    m_v4.family_emb.weight.normal_(0.0, 0.5)
    m_v4.film_gamma.weight.normal_(0.0, 0.1)   # 打开 FiLM 通路（验证接线，非训练动力学）
    m_v4.film_gamma.bias.normal_(0.0, 0.1)
    m_v4.film_beta.weight.normal_(0.0, 0.1)
    m_v4.film_beta.bias.normal_(0.0, 0.1)
p4_fam_p = fwd(m_v4, FAM)
p4_none_p = fwd(m_v4, None)
assert not torch.equal(p4_fam_p["pred_ligand_pos"], p4_none_p["pred_ligand_pos"])
assert not torch.equal(p4_fam_p["pred_ligand_pos"], fwd(m_v4, FAM_SWAP)["pred_ligand_pos"])
assert not torch.equal(p4_fam_p["condition"], p4_none_p["condition"])

m_v4.zero_grad()
t = torch.full((B,), 50, dtype=torch.long)
res = m_v4.get_diffusion_loss(
    protein_pos=pos_p, protein_v=v_p, batch_protein=batch_p,
    ligand_pos=pos_l, ligand_v=v_l, batch_ligand=batch_l, time_step=t,
    neg_protein_pos=pos_n, neg_protein_v=v_n, batch_neg=batch_n, family_idx=FAM)
(res["loss"] + res["loss_neg"]).backward()
g = m_v4.family_emb.weight.grad
assert g is not None and float(g.abs().sum()) > 0.0, "family_emb 无梯度（家族信号断链）"
# family=None 时 family_emb 不进图（grad 保持 None——上一分支的 backward 已清零重算）
m_v4.zero_grad()
res0 = m_v4.get_diffusion_loss(
    protein_pos=pos_p, protein_v=v_p, batch_protein=batch_p,
    ligand_pos=pos_l, ligand_v=v_l, batch_ligand=batch_l, time_step=t,
    neg_protein_pos=pos_n, neg_protein_v=v_n, batch_neg=batch_n, family_idx=None)
(res0["loss"] + res0["loss_neg"]).backward()
assert m_v4.family_emb.weight.grad is None or float(m_v4.family_emb.weight.grad.abs().sum()) == 0.0

# sample_diffusion 透传：小步数可跑，且家族改变采样结果（eval + 固定种子双跑对比）
with torch.random.fork_rng():
    torch.manual_seed(7)
    r_a = m_v4.sample_diffusion(
        protein_pos=pos_p, protein_v=v_p, batch_protein=batch_p,
        init_ligand_pos=pos_l, init_ligand_v=v_l, batch_ligand=batch_l,
        num_steps=3, center_pos_mode="protein",
        neg_protein_pos=pos_n, neg_protein_v=v_n, batch_neg=batch_n, family_idx=FAM)
    torch.manual_seed(7)
    r_b = m_v4.sample_diffusion(
        protein_pos=pos_p, protein_v=v_p, batch_protein=batch_p,
        init_ligand_pos=pos_l, init_ligand_v=v_l, batch_ligand=batch_l,
        num_steps=3, center_pos_mode="protein",
        neg_protein_pos=pos_n, neg_protein_v=v_n, batch_neg=batch_n, family_idx=FAM_SWAP)
assert r_a["pos"].shape == pos_l.shape and not torch.equal(r_a["pos"], r_b["pos"])
print("[3] family connectivity OK (output splits, grad reaches family_emb, "
      "None untouches it, sampling responds)")

# ============================================================================
# [4] 家族旋钮探针：旁路(零初始化)=0 vs 连通(扰动后)>0；全同标签判读保护
# ============================================================================
m_zero = make_model(4)
div_zero = cm.family_knob_probe(
    m_zero, pos_p, v_p, batch_p, pos_l, v_l, batch_l, pos_n, v_n, batch_n, FAM)
assert div_zero["knob_div"] == 0.0 and not div_zero["degenerate_families"]
div_conn = cm.family_knob_probe(
    m_v4, pos_p, v_p, batch_p, pos_l, v_l, batch_l, pos_n, v_n, batch_n, FAM)
assert div_conn["knob_div"] > 1e-6, div_conn
div_degen = cm.family_knob_probe(
    m_v4, pos_p, v_p, batch_p, pos_l, v_l, batch_l, pos_n, v_n, batch_n,
    torch.full((B,), 6))
assert div_degen["degenerate_families"] and div_degen["knob_div"] == 0.0
assert div_conn["knob_div"] > 100 * max(div_zero["knob_div"], 1e-12)
print("[4] family_knob_probe OK (bypass 0.0 vs connected %.4f A; degenerate guarded)"
      % div_conn["knob_div"])

# ============================================================================
# [5] FamilyAnnotationTable + TriplePocketDataset._attach_family
# ============================================================================
tmp = tempfile.mkdtemp(prefix="v4b1_test_")
anno_csv = Path(tmp) / "anno_master.csv"
rows_csv = [
    "idx,protein_filename,uniprot,family_label,mapping_status,in_pose_split",
    "0,pdb_a.pdb,U1,FGFR1,ok_chain,train",
    "1,pdb_b.pdb,U2,fgfr2,ok_chain,test",
    "2,pdb_c.pdb,U3,FGFR3,ok_chain,none",       # LMDB 空洞由 slot 集体现（无 3/4）
    "5,pdb_d.pdb,U4,FGFR4,ok_chain,train",
    "10,pdb_e.pdb,U5,other_rtk,ok_chain,train",
    "11,pdb_f.pdb,U6,non_rtk_kinase,ok_chain,train",
    "12,pdb_g.pdb,U7,non_kinase,ok_chain,train",
    "13,pdb_h.pdb,,ambiguous,ambiguous,none",   # ambiguous → unknown
    "14,pdb_i.pdb,,no_mapping,no_mapping,none",  # no_mapping → unknown
    "15,pdb_j.pdb,U8,kinase_like,ok_chain,train",  # 未知名 → unknown（计数）
    "16,pdb_j.pdb,U8,FGFR1,ok_chain,train",     # 重复 protein_filename（保留首见）
]
anno_csv.write_text("\n".join(rows_csv) + "\n", encoding="utf-8")
tab = ds_mod.FamilyAnnotationTable(str(anno_csv))
assert tab.lookup("pdb_a.pdb") == 0 and tab.lookup("pdb_b.pdb") == 1
assert tab.lookup("pdb_e.pdb") == 4 and tab.lookup("pdb_g.pdb") == 6
assert tab.lookup("pdb_h.pdb") == 7 and tab.lookup("pdb_i.pdb") == 7
assert tab.lookup("pdb_j.pdb") == 7                     # 重复行首见=unknown(ambiguous 行)
assert tab.lookup("pdb_missing.pdb") == 7               # 查不到 → unknown
assert tab.lookup(None) == 7 and tab.lookup("") == 7
assert tab.stats["n_rows"] == 11 and tab.stats["n_unique_filenames"] == 10
assert tab.stats["n_duplicated_filenames"] == 1
assert tab.stats["unknown_label_values"] == {"kinase_like": 1}
assert tab.stats["n_ambiguous_rows"] == 2 and tab.stats["n_unknown_label_rows"] == 3
assert tab.slot_family == {0: 0, 1: 1, 2: 2, 5: 3, 10: 4, 11: 5, 12: 6,
                           13: 7, 14: 7, 15: 7, 16: 0}

# anno 缺文件 → 硬失败（fail-fast，不静默退化）
try:
    ds_mod.FamilyAnnotationTable(str(Path(tmp) / "nope.csv"))
    assert False
except FileNotFoundError:
    pass

# 数据集侧附加（不触发负池 lazy init；base_dataset=None 仅作占位）
ds = ds_mod.TriplePocketDataset(base_dataset=None, neg_lmdb_path="dummy",
                                neg_labels_path=str(Path(tmp) / "unused.json"),
                                anno_csv=str(anno_csv))
for fn, want in (("pdb_c.pdb", 2), ("pdb_h.pdb", 7), ("pdb_not_in_anno.pdb", 7)):
    d = types.SimpleNamespace(protein_filename=fn)
    ds._attach_family(d)
    assert d.family_idx == want, (fn, d.family_idx)
d = types.SimpleNamespace()            # 无 protein_filename 属性
ds._attach_family(d)
assert d.family_idx == 7
snap = ds.family_stats()
assert snap["n_samples"] == 4 and snap["family_counts"]["fgfr3"] == 1
assert snap["family_counts"]["unknown"] == 3
assert snap["n_miss_not_in_table"] == 1 and snap["n_miss_no_filename"] == 1
# anno_csv=None（显式缺省）→ unknown 全兜底 + no_table 计数（v2 兼容路径）
ds2 = ds_mod.TriplePocketDataset(base_dataset=None, neg_lmdb_path="dummy",
                                 anno_csv=None)
assert ds2._anno is None
d2 = types.SimpleNamespace(protein_filename="pdb_a.pdb")
ds2._attach_family(d2)
assert d2.family_idx == 7 and ds2.family_stats()["n_miss_no_table"] == 1
print("[5] FamilyAnnotationTable + attach OK (join/aliases/dup/slot map/hard-fail/stats)")

# ============================================================================
# [6] sanity 置换非平凡性：无不动点；全同数组拒绝
# ============================================================================
rng = np.random.default_rng(2021)
arr = np.array([0, 1, 2, 3, 0, 1])
perm = sanity._derangement(arr, rng)
assert perm.shape == arr.shape and not np.array_equal(perm, arr)
assert all(perm[i] != arr[i] for i in range(len(arr))), "derangement 有不动点"
mixed = sanity._family_permutation(arr, rng)
assert not np.array_equal(mixed, arr)
try:
    sanity._family_permutation(np.array([7, 7, 7, 7]), rng)
    assert False, "全同数组应拒绝"
except RuntimeError:
    pass
print("[6] sanity family permutation OK (no fixed points; constant array rejected)")

# ============================================================================
# [7] warm-start 键集合断言 + main() 全 round-trip
#     （统一用 yml 配置维度的模型——vendor sd 与 main() 构建的模型形状须一致）
# ============================================================================
import utils.transforms as trans_v  # noqa: E402  (vendor, shim 环境下可导入)

yml = Path(tmp) / "tiny_v4b1.yml"
yml.write_text("""
data:
  name: pl
  path: ./dummy
  transform:
    ligand_atom_mode: add_aromatic
model:
  model_mean_type: C0
  beta_schedule: sigmoid
  beta_start: 1.e-7
  beta_end: 2.e-3
  v_beta_schedule: cosine
  v_beta_s: 0.01
  num_diffusion_timesteps: 100
  loss_v_weight: 100.
  sample_time_method: symmetric
  time_emb_dim: 0
  time_emb_mode: simple
  center_pos_mode: protein
  node_indicator: True
  model_type: uni_o2
  num_blocks: 1
  num_layers: 2
  hidden_dim: 32
  n_heads: 4
  edge_feat_dim: 4
  num_r_gaussian: 20
  knn: 6
  num_node_types: 8
  act_fn: relu
  norm: True
  cutoff_mode: knn
  ew_net_type: global
  num_x2h: 1
  num_h2x: 1
  r_max: 10.
  x2h_out_fc: False
  sync_twoup: False
  pocket_encoder:
    num_layers: 1
    hidden_dim: 32
    k: 6
    edge_feat_dim: 4
    num_r_gaussian: 20
    act_fn: relu
    norm: True
condition:
  mode: contrastive
  version: 4
  infonce_k: 3
  infonce_tau: 1.0
train:
  seed: 2021
  batch_size: 2
  num_workers: 0
  n_acc_batch: 1
  max_iters: 100
  val_freq: 50
  ckpt_freq: 100
  pos_noise_std: 0.1
  max_grad_norm: 8.0
  optimizer:
    type: adam
    lr: 5.e-4
    weight_decay: 0
    beta1: 0.95
    beta2: 0.999
  scheduler:
    type: plateau
    factor: 0.6
    patience: 10
    min_lr: 1.e-6
""", encoding="utf-8")
import utils.misc as misc  # noqa: E402  (vendor, shim 环境下可导入)

CFG_YML = misc.load_config(str(yml))
PROT_DIM = trans_v.FeaturizeProteinAtom().feature_dim           # 27
LIG_DIM = trans_v.FeaturizeLigandAtom("add_aromatic").feature_dim


def make_yml_model(seed):
    torch.manual_seed(seed)
    m = cm.ContrastiveScoreModel(
        CFG_YML.model, protein_atom_feature_dim=PROT_DIM,
        ligand_atom_feature_dim=LIG_DIM, condition_config=CFG_YML.condition)
    m.eval()
    return m


m_src = make_yml_model(777)     # 充当"vendor"权重来源（含随机新分支——会被剥离）
with torch.no_grad():
    m_src.family_emb.weight.normal_(0.0, 0.5)
fake_vendor = {k: v.clone() for k, v in m_src.state_dict().items()
               if not k.startswith(warm.NEW_BRANCH_PREFIXES)}
m_dst = make_yml_model(999)     # 与 m_src 初始化不同
warm.verify_vendor_warm_start(m_dst, fake_vendor, verbose=False)
sd_dst = m_dst.state_dict()
assert torch.equal(sd_dst["protein_atom_emb.weight"], fake_vendor["protein_atom_emb.weight"])
assert float(m_dst.family_emb.weight.abs().sum()) == 0.0   # 未装载 → 保持零初始化

# 破坏 1：vendor 缺主干键 → offenders 断言（静默随机主干防线）
trunk_key = next(k for k in fake_vendor if k.startswith("refine_net."))
bad1 = {k: v for k, v in fake_vendor.items() if k != trunk_key}
m_t1 = make_yml_model(999)
try:
    warm.verify_vendor_warm_start(m_t1, bad1, verbose=False)
    assert False, "缺主干键应报错"
except AssertionError:
    pass
# 破坏 2：vendor 带模型没有的键 → unexpected 断言
bad2 = dict(fake_vendor)
bad2["bogus.module.weight"] = torch.zeros(3)
m_t2 = make_yml_model(999)
try:
    warm.verify_vendor_warm_start(m_t2, bad2, verbose=False)
    assert False, "unexpected 键应报错"
except AssertionError:
    pass
# 破坏 3：形状不匹配 → load_state_dict 自身报错（不静默）
bad3 = dict(fake_vendor)
bad3["protein_atom_emb.weight"] = torch.zeros(3, 3)
m_t3 = make_yml_model(999)
try:
    warm.verify_vendor_warm_start(m_t3, bad3, verbose=False)
    assert False, "形状不匹配应报错"
except RuntimeError:
    pass

# main() 全链路：小配置 yml → warm ckpt → restore 兼容装载（strict + optimizer/
# scheduler/RNG 回读）——即 train_contrastive.restore_checkpoint 的键契约
vendor_pt = Path(tmp) / "fake_vendor.pt"
torch.save({"model": fake_vendor}, str(vendor_pt))
out_pt = Path(tmp) / "warm_start.pt"
sys.argv = ["warm_start_from_vendor.py", "--config", str(yml),
            "--vendor-ckpt", str(vendor_pt), "--out", str(out_pt), "--device", "cpu"]
warm.main()
assert out_pt.exists()
ckpt = torch.load(str(out_pt), map_location="cpu", weights_only=False)
assert ckpt["iteration"] == 0 and ckpt["best_loss"] is None
assert ckpt["condition_config"]["version"] == 4 and ckpt["condition_config"]["n_family"] == 8
assert ckpt["warm_start_meta"]["vendor_entries"] == len(fake_vendor)
# restore 兼容：新模型 strict 装载 + optimizer/scheduler/RNG 状态回读
import utils.train as utils_train  # noqa: E402  (vendor)

cfg2 = CFG_YML
m_rt = cm.ContrastiveScoreModel(
    cfg2.model, protein_atom_feature_dim=PROT_DIM,
    ligand_atom_feature_dim=LIG_DIM, condition_config=cfg2.condition)
m_rt.load_state_dict(ckpt["model"])                       # strict=True 隐含
opt_rt = utils_train.get_optimizer(cfg2.train.optimizer, m_rt)
sch_rt = utils_train.get_scheduler(cfg2.train.scheduler, opt_rt)
opt_rt.load_state_dict(ckpt["optimizer"])                 # 空 optimizer 状态可回读
sch_rt.load_state_dict(ckpt["scheduler"])
torch.set_rng_state(ckpt["torch_rng"].cpu())
np.random.set_state(ckpt["np_rng"])
import random as _random  # noqa: E402
_random.setstate(ckpt["py_rng"])
assert float(m_rt.family_emb.weight.abs().sum()) == 0.0
assert torch.equal(m_rt.protein_atom_emb.weight, fake_vendor["protein_atom_emb.weight"])
print("[7] warm-start OK (key-set asserts incl. 3 corruptions; main() round-trip "
      "strict-load + optimizer/scheduler/RNG restore)")

# ============================================================================
# [8] 门禁汇总纯逻辑：positional/slot 双语义、FGFR=0 FAIL / >0 PASS、byte 序
# ============================================================================
anno_gate = gate.load_anno_rows(str(anno_csv))
# byte 序：slots {0,1,2,5,10,11,12,13,14,15,16} 的字符串序 = 0,1,10,11,12,13,14,15,16,2,5
order = gate.byte_ordered_slots(anno_gate["rows"].keys())
assert order == [0, 1, 10, 11, 12, 13, 14, 15, 16, 2, 5], order
rep = gate.summarize_support({"train": [0, 1, 2], "test": [3, 4]}, anno_gate)
assert rep["sides"]["train"]["index_mode"] == "positional"
# positional: pos0→slot0(fgfr1) pos1→slot1(fgfr2) pos2→slot10(other_rtk) → FGFR=2
assert rep["sides"]["train"]["fgfr_total"] == 2, rep["sides"]["train"]
assert rep["sides"]["train"]["per_family"]["other_rtk"] == 1
assert rep["verdict"] == "PASS"
# train 全是非 FGFR（pos 2→slot10 other_rtk, pos 3→slot11 non_rtk, pos 4→slot12 non_kinase）
rep0 = gate.summarize_support({"train": [2, 3, 4], "test": [0]}, anno_gate)
assert rep0["sides"]["train"]["fgfr_total"] == 0 and rep0["verdict"] == "FAIL"
# slot 语义（max ≥ 条目数自动判别）：slot 5=fgfr4、slot 99 越界→unknown
rep_slot = gate.summarize_support({"train": [5, 99], "test": [0]},
                                  anno_gate, slot_order=order)
assert rep_slot["sides"]["train"]["index_mode"] == "slot"
assert rep_slot["sides"]["train"]["fgfr_total"] == 1
assert rep_slot["sides"]["train"]["n_out_of_range"] + \
    rep_slot["sides"]["train"]["n_slot_not_in_anno"] >= 1
# byte 序深层校验：pos 9/10 → slot 2(fgfr3)/slot 5(fgfr4)（数值序假设会给出完全
# 不同的家族——此断言专防"禁 range 假设"被破坏）；越界值由 slot 模式自动兜底
rep_deep = gate.summarize_support({"train": [9, 10], "test": [0]}, anno_gate)
assert rep_deep["sides"]["train"]["per_family"]["fgfr3"] == 1
assert rep_deep["sides"]["train"]["per_family"]["fgfr4"] == 1
assert rep_deep["sides"]["train"]["fgfr_total"] == 2
print("[8] gate summarize OK (byte order, positional/slot modes, FGFR=0 FAIL vs >0 PASS)")

# ============================================================================
# [9] v4_b1 yml 关键字段（v2 yml 语义不受影响的缺省契约由 [2] 的 None 路径把守）
# ============================================================================
import yaml  # noqa: E402

cfg_yml = yaml.safe_load(open(CODE_DIR / "configs_s2021.yml",
                              encoding="utf-8"))
cond = cfg_yml["condition"]
assert cond["version"] == 4 and cond["mode"] == "contrastive"
assert cond["anno_csv"] and "anno_master" in cond["anno_csv"]
assert cond["infonce_k"] == 3 and cond["infonce_tau"] == 1.0
assert "neg_context" not in cond and "infonce_margin_cap" not in cond  # 不带 v3 机制
assert cond["lambda_neg"] == 0.1 and cond["warmup_iters"] == 5000
tr = cfg_yml["train"]
assert tr["batch_size"] == 2 and tr["n_acc_batch"] == 4     # 16G 起步
assert tr["knob_diag_freq"] == 1000 and tr["knob_mode"] == "family"
assert cfg_yml["data"]["transform"]["random_rot"] is False
assert cfg_yml["model"]["pocket_encoder"]["hidden_dim"] == cfg_yml["model"]["hidden_dim"]
print("[9] v4_b1 yml fields OK (version/anno_csv/batch2xaccum4/knob; no v3 fields)")

print("CPU_TEST_OK")
