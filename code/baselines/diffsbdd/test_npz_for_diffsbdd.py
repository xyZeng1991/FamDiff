#!/usr/bin/env python3
"""npz_for_diffsbdd.py 纯 assert 自测（无需 lmdb/torch/rdkit，可直接运行）。

用临时目录构造 3 条合成 lmdb record 字节流（2 条健康 + 1 条损坏）注入
run_conversion，端到端验证：
  1) 官方 DiffSBDD ProcessedLigandPocketDataset 所需 npz 键与样本切分完整性；
  2) --no_H 去氢、crossdock_full 元素编码（含 others 兜底）、坐标保真；
  3) 损坏 record 跳过计数、--limit 截断、size_distribution.npy 统计。
运行: python deploy/test_npz_for_diffsbdd.py
"""
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npz_for_diffsbdd as conv  # noqa: E402


def make_records():
    """按 DATA_PIPELINE_PLAN.md §2 的真实 schema 合成 3 条 record（numpy 版张量）。"""
    # rec0: 健康。配体 7 原子（C,N,O,Cl + 3H），口袋 6 原子（C,O,N,Fe + 2H）
    r0 = {
        "ligand_element": np.array([6, 7, 8, 17, 1, 1, 1], dtype=np.int64),
        "ligand_pos": (np.arange(21, dtype=np.float32).reshape(7, 3) * 0.1),
        "protein_element": np.array([6, 8, 7, 26, 1, 1], dtype=np.int64),
        "protein_pos": (np.arange(18, dtype=np.float32).reshape(6, 3) * 0.2),
        "protein_filename": "xx/4i5h_A_rec_4i5h_lig_pocket10.pdb",
        "ligand_filename": "xx/4i5h_lig_tt_docked_0.sdf",
    }
    # rec1: 健康极小。配体 N,O；口袋 C,C,C（无氢）
    r1 = {
        "ligand_element": np.array([7, 8], dtype=np.int64),
        "ligand_pos": np.arange(6, dtype=np.float32).reshape(2, 3),
        "protein_element": np.array([6, 6, 6], dtype=np.int64),
        "protein_pos": np.arange(9, dtype=np.float32).reshape(3, 3),
        "protein_filename": "yy/4nd7_A_rec_pocket10.pdb",
        "ligand_filename": "yy/4nd7_lig.sdf",
    }
    return [
        (b"0", pickle.dumps(r0)),
        (b"1", pickle.dumps(r1)),
        (b"2", b"\x80\x03not-a-valid-pickle"),  # 损坏字节流 -> corrupt_pickle
    ]


def _split_like_official(arr, mask):
    """逐字复刻 DiffSBDD dataset.py 的样本切分逻辑，验证加载端兼容性。"""
    sections = np.where(np.diff(mask))[0] + 1
    return np.split(arr, sections)


def main():
    records = make_records()
    name0 = "xx/4i5h_A_rec_4i5h_lig_pocket10.pdb_xx/4i5h_lig_tt_docked_0.sdf"
    name1 = "yy/4nd7_A_rec_pocket10.pdb_yy/4nd7_lig.sdf"

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "processed"
        stats = conv.run_conversion(records, out)

        # --- 计数统计 ---
        assert stats["read"] == 3, stats
        assert stats["ok"] == 2, stats
        assert stats["skipped"] == {"corrupt_pickle": 1}, stats
        assert stats["h_removed"] == 5, stats            # rec0 去 3+2 个 H
        assert set(stats["splits"]) == {"train"}, stats   # 样本少时全部归 train
        assert stats["splits"]["train"]["samples"] == 2, stats
        assert stats["splits"]["train"]["atoms_lig"] == 6, stats   # 4 + 2
        assert stats["splits"]["train"]["atoms_pk"] == 7, stats    # 4 + 3
        assert not (out / "val.npz").exists(), "样本<=300 时不应生成 val.npz"
        assert not list(out.glob(".tmp_chunks_*")), "临时 chunk 目录未清理"

        # --- npz 字段完整性 ---
        npz_path = out / "train.npz"
        assert npz_path.exists()
        with np.load(npz_path, allow_pickle=True) as f:  # allow_pickle 同官方加载端
            keys = set(f.files)
            assert keys == {"names", "lig_coords", "lig_one_hot", "lig_mask",
                            "pocket_coords", "pocket_one_hot", "pocket_mask"}, keys
            lig_x, lig_oh, lig_m = f["lig_coords"], f["lig_one_hot"], f["lig_mask"]
            pk_x, pk_oh, pk_m = f["pocket_coords"], f["pocket_one_hot"], f["pocket_mask"]
            names = f["names"]

        assert names.tolist() == [name0, name1], names.tolist()
        assert names.dtype.kind == "U", "names 应为定宽 unicode 数组（官方同款）"

        # 形状自洽：坐标行数 = one_hot 行数 = mask 长度
        assert lig_x.shape == (6, 3) and lig_oh.shape == (6, 11)
        assert pk_x.shape == (7, 3) and pk_oh.shape == (7, 11)
        assert lig_m.shape == (6,) and pk_m.shape == (7,)
        assert lig_oh.dtype == np.float32 and pk_oh.dtype == np.float32
        assert lig_m.dtype == np.int64 and pk_m.dtype == np.int64

        # one_hot 行归一 + 元素编码正确（去氢后）
        assert np.allclose(lig_oh.sum(1), 1.0) and np.allclose(pk_oh.sum(1), 1.0)
        assert lig_oh.argmax(1).tolist() == [0, 1, 2, 6, 1, 2], "C,N,O,Cl | N,O"
        assert pk_oh.argmax(1).tolist() == [0, 2, 1, 10, 0, 0, 0], "C,O,N,others | C*3"
        assert int(pk_oh[:, conv.OTHER_IDX].sum()) == 1, "Fe(Z=26) 应落入 others"

        # 坐标保真：去氢后保留原子坐标与源一致（顺序不变）
        d0, d1 = pickle.loads(records[0][1]), pickle.loads(records[1][1])
        exp_lig_x = np.concatenate([
            d0["ligand_pos"][np.array([0, 1, 2, 3])],   # 前 4 个重原子（尾部 3H 被剔）
            d1["ligand_pos"]])
        exp_pk_x = np.concatenate([
            d0["protein_pos"][np.array([0, 1, 2, 3])],  # Fe 在第 4 位保留为 others
            d1["protein_pos"]])
        assert np.allclose(lig_x, exp_lig_x.astype(np.float32)), "配体坐标不符"
        assert np.allclose(pk_x, exp_pk_x.astype(np.float32)), "口袋坐标不符"

        # mask 分组合法且与样本序一致
        assert np.all(np.diff(lig_m) >= 0) and np.all(np.diff(pk_m) >= 0)
        assert lig_m.tolist() == [0, 0, 0, 0, 1, 1]
        assert pk_m.tolist() == [0, 0, 0, 0, 1, 1, 1]

        # --- 用官方 dataset.py 的切分逻辑做端到端回放 ---
        lig_parts = _split_like_official(lig_x, lig_m)
        pk_parts = _split_like_official(pk_x, pk_m)
        assert [len(p) for p in lig_parts] == [4, 2]
        assert [len(p) for p in pk_parts] == [4, 3]
        assert np.allclose(lig_parts[1], d1["ligand_pos"])
        assert np.allclose(pk_parts[1], d1["protein_pos"])

        # --- size_distribution.npy ---
        sd_path = out / "size_distribution.npy"
        assert sd_path.exists()
        sd = np.load(sd_path)
        raw = np.zeros((5, 5))          # n_lig∈{4,2}, n_pk∈{4,3}
        raw[4, 4] += 1
        raw[2, 3] += 1
        expect = conv.gaussian_smooth(raw, 1.0)   # 与生产路径同一实现
        assert sd.shape == (5, 5), sd.shape
        assert np.allclose(sd, expect)
        assert sd.min() >= 0 and 0 < sd.sum() <= 2.0 + 1e-9
        # 零填充平滑下，位于角落的 (4,4) 泄漏大部分质量，与 (2,3) 同为 ~0.172 并列主峰
        assert np.unravel_index(sd.argmax(), sd.shape) == (2, 3), "argmax 取首个并列峰 (2,3)"
        assert 0.15 < sd[4, 4] <= 1.0, "角峰 (4,4) 应有残余质量"
        # 有 scipy 时校验纯 numpy 回退实现与 scipy 逐元素一致（超算无 scipy 也正确）
        try:
            from scipy.ndimage import gaussian_filter
        except ImportError:
            pass
        else:
            ref = gaussian_filter(raw, sigma=1.0, order=0,
                                  mode="constant", cval=0.0, truncate=4.0)
            fb = conv._gaussian_smooth_fallback(raw, 1.0)
            assert np.allclose(fb, ref, atol=1e-12), "回退平滑与 scipy 不一致"

        assert (out / "summary.txt").exists()
        assert "ATOM_ENCODER" in (out / "summary.txt").read_text(encoding="utf-8")

    # --- --limit 截断语义：只消费 1 条 record ---
    with tempfile.TemporaryDirectory() as td:
        stats = conv.run_conversion(records, Path(td) / "mini", limit=1)
        assert stats["read"] == 1 and stats["ok"] == 1, stats
        with np.load(Path(td) / "mini" / "train.npz", allow_pickle=True) as f:
            assert len(f["names"]) == 1
            assert f["lig_mask"].tolist() == [0, 0, 0, 0]

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
