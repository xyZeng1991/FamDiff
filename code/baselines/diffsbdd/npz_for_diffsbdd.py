#!/usr/bin/env python3
"""TargetDiff 格式 lmdb -> DiffSBDD ProcessedLigandPocketDataset 所需 npz 转换器。

背景:
  超算已有 TargetDiff 管线产出的单文件 lmdb（deploy/04_extract_pockets.py 链路）:
  crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb。
  本脚本将其流式转换为 DiffSBDD 官方 process_crossdock.py 同款 npz 数据集，
  供 vendor/DiffSBDD 的 dataset.ProcessedLigandPocketDataset 直接加载训练
  （np.load(npz_path, allow_pickle=True) + lig/pocket_mask 切分 + size_distribution.npy）。

输入 lmdb record 字段假设（依据 DATA_PIPELINE_PLAN.md §2 对该 lmdb 的实读结论、
deploy/05_leakage_check_lmdb.py 与 slurm/04_pockets.sbatch 的实际访问代码）:
  key   : b'<十进制整数下标>'，插入序即位置序（与 pose_split.pt 整数下标一致）
  value : pickle dict，数组值为 torch.Tensor（鸭子类型兼容 numpy 数组）:
    ligand_element   [N_l]   int64   原子序数          （必需）
    ligand_pos       [N_l,3] float32 坐标 (Å)         （必需）
    protein_element  [N_p]   int64   原子序数          （必需）
    protein_pos      [N_p,3] float32 坐标 (Å)         （必需）
    protein_filename / ligand_filename: str -> 拼成 names（缺失时用 lmdb 下标兜底）

输出（布局对齐官方 process_crossdock.py --outdir）:
  <out-dir>/train.npz、val.npz、test.npz ...
    键名与官方 saveall() 完全一致:
      names / lig_coords / lig_one_hot / lig_mask /
      pocket_coords / pocket_one_hot / pocket_mask
    即语义上的 ligand_pos(=lig_coords)、ligand_atom_types(=lig_one_hot)、
    pocket_pos(=pocket_coords)、pocket_atom_types(=pocket_one_hot) + 样本边界 mask。
  <out-dir>/size_distribution.npy : 配体/口袋节点数联合直方图
    （gaussian sigma 平滑，复刻官方 get_n_nodes；由 train 切分统计）
  <out-dir>/summary.txt : 元素表与计数摘要（溯源用）

元素表: 写死为 DiffSBDD constants.py 的 crossdock_full atom_encoder（11 类含 others），
  出处注释见下方 ATOM_ENCODER。氢原子一律剔除（--no_H 语义）;
  配体遇未知元素整条跳过并计数（复刻官方 KeyError 跳条目行为）,
  口袋未知元素落入 others 列（复刻官方 full-atom 分支）。

流式设计: 逐条读取 -> 有界缓冲 -> 按原子数阈值落盘临时 chunk (.npz) ->
  最终以 zipfile 流式拼接为最终 npz（内存占用 O(chunk)，不整库载入）。
无 --split 时全部样本进 train 并抽尾部 VAL_COUNT 条做 val（确定性）。

用法:
  python deploy/npz_for_diffsbdd.py --lmdb <...lmdb> --out-dir <dir> \
      [--split crossdocked_pocket10_pose_split.pt] [--limit N]
超算批跑: deploy/slurm/npz_convert.sbatch
本地自测: python deploy/test_npz_for_diffsbdd.py
"""
import argparse
import io
import os
import pickle
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 元素表（写死）
# 出处: DiffSBDD 官方仓库 https://github.com/arneschneuing/DiffSBDD (main 分支)
#       constants.py -> dataset_params['crossdock_full']['atom_encoder'] =
#         {'C':0,'N':1,'O':2,'S':3,'B':4,'Br':5,'Cl':6,'P':7,'I':8,'F':9,'others':10}
# 即 process_crossdock.py 非 --ca_only 分支（--no_H 全原子口袋）所用的 11 类编码；
# 训练端 lightning_modules/constants 亦按此表取 bond/LJ 参数，顺序不可改动。
# ---------------------------------------------------------------------------
ATOM_ENCODER = {"C": 0, "N": 1, "O": 2, "S": 3, "B": 4,
                "Br": 5, "Cl": 6, "P": 7, "I": 8, "F": 9, "others": 10}
OTHER_IDX = ATOM_ENCODER["others"]
NUM_ATOM_TYPES = len(ATOM_ENCODER)
H_Z = 1
# 原子序数 -> encoder 下标（仅 encoder 覆盖的元素；Z=1 的 H 在编码前剔除）
Z_TO_CODE = {6: 0, 7: 1, 8: 2, 16: 3, 5: 4, 35: 5, 17: 6, 15: 7, 53: 8, 9: 9}

VAL_COUNT = 300  # 无 split 文件时仿官方抽作 val 的样本数

NPZ_KEYS = ("lig_coords", "lig_one_hot", "lig_mask",
            "pocket_coords", "pocket_one_hot", "pocket_mask")


def _to_ndarray(v):
    # lmdb 值里的坐标/元素可能是 torch.Tensor 或 numpy 数组；用鸭子类型避免强依赖 torch
    if hasattr(v, "numpy"):
        v = v.detach().cpu().numpy()
    return np.asarray(v)


class _Skip(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _encode_elements(z_arr, strict):
    """原子序数数组 -> encoder 下标数组。strict=True 用于配体：未知元素返回 None。"""
    z = z_arr.astype(np.int64, copy=False)
    codes = np.full(z.shape[0], OTHER_IDX, dtype=np.int64)
    for zv, code in Z_TO_CODE.items():
        codes[z == zv] = code
    if strict and bool(np.any((z != H_Z) & (codes == OTHER_IDX))):
        return None
    return codes


def convert_record(d, fallback_name):
    """单条 record dict ->
    (name, lig_xyz, lig_one_hot, pk_xyz, pk_one_hot, n_lig, n_pk, n_H_removed)。
    字段缺失/形状不符/空口袋等失败情形抛 _Skip(reason)。"""
    missing = [k for k in ("ligand_element", "ligand_pos",
                           "protein_element", "protein_pos") if k not in d]
    if missing:
        raise _Skip("missing_field")

    lig_z = _to_ndarray(d["ligand_element"]).reshape(-1)
    pk_z = _to_ndarray(d["protein_element"]).reshape(-1)
    lig_xyz = _to_ndarray(d["ligand_pos"]).astype(np.float32, copy=False).reshape(-1, 3)
    pk_xyz = _to_ndarray(d["protein_pos"]).astype(np.float32, copy=False).reshape(-1, 3)

    if lig_xyz.shape[0] != lig_z.shape[0] or pk_xyz.shape[0] != pk_z.shape[0]:
        raise _Skip("shape_mismatch")
    if lig_xyz.shape[0] == 0 or pk_xyz.shape[0] == 0:
        raise _Skip("empty_input")
    if not (np.isfinite(lig_xyz).all() and np.isfinite(pk_xyz).all()):
        raise _Skip("nonfinite_coords")

    # 去氢（DiffSBDD --no_H 语义），再编码
    lig_keep = lig_z != H_Z
    pk_keep = pk_z != H_Z
    n_h = int((~lig_keep).sum() + (~pk_keep).sum())
    lig_codes = _encode_elements(lig_z[lig_keep], strict=True)
    pk_codes = _encode_elements(pk_z[pk_keep], strict=False)
    if lig_codes is None:
        raise _Skip("unknown_ligand_element")
    lig_x = np.ascontiguousarray(lig_xyz[lig_keep])
    pk_x = np.ascontiguousarray(pk_xyz[pk_keep])
    if lig_x.shape[0] == 0 or pk_x.shape[0] == 0:
        raise _Skip("empty_after_noH")

    def one_hot(codes):
        oh = np.zeros((codes.shape[0], NUM_ATOM_TYPES), dtype=np.float32)
        oh[np.arange(codes.shape[0]), codes] = 1.0
        return oh

    pf, lf = d.get("protein_filename"), d.get("ligand_filename")
    name = f"{pf}_{lf}" if pf and lf else fallback_name
    n_lig, n_pk = int(lig_x.shape[0]), int(pk_x.shape[0])
    return name, lig_x, one_hot(lig_codes), pk_x, one_hot(pk_codes), n_lig, n_pk, n_h


class _SplitState:
    """单个切分的流式缓冲与 chunk 落盘状态。"""

    def __init__(self, name, tmp_dir, chunk_atoms):
        self.name = name
        self.tmp_dir = Path(tmp_dir)
        self.chunk_atoms = chunk_atoms
        self.buf = {k: [] for k in NPZ_KEYS}
        self.buf_atoms = {"lig": 0, "pk": 0}
        self.chunk_files = []
        self.totals = {k: 0 for k in NPZ_KEYS}
        self.meta = {}
        self.names = []
        self.sizes = []          # [(n_lig, n_pk), ...]，train 侧用于直方图
        self.n_samples = 0
        self.atoms_lig = 0
        self.atoms_pk = 0
        self._seq = 0

    def add(self, name, lig_x, lig_oh, pk_x, pk_oh, n_lig, n_pk):
        sid = self.n_samples
        self.names.append(name)
        self.buf["lig_coords"].append(lig_x)
        self.buf["lig_one_hot"].append(lig_oh)
        self.buf["lig_mask"].append(np.full(n_lig, sid, dtype=np.int64))
        self.buf["pocket_coords"].append(pk_x)
        self.buf["pocket_one_hot"].append(pk_oh)
        self.buf["pocket_mask"].append(np.full(n_pk, sid, dtype=np.int64))
        self.buf_atoms["lig"] += n_lig
        self.buf_atoms["pk"] += n_pk
        self.n_samples += 1
        self.atoms_lig += n_lig
        self.atoms_pk += n_pk
        self.sizes.append((n_lig, n_pk))
        if self.buf_atoms["lig"] >= self.chunk_atoms or \
                self.buf_atoms["pk"] >= self.chunk_atoms:
            self.flush()

    def flush(self):
        if not self.buf["lig_mask"]:
            return
        arrays = {}
        for k in NPZ_KEYS:
            a = np.concatenate(self.buf[k], axis=0)
            arrays[k] = a
            self.totals[k] += int(a.shape[0])
            meta = (a.dtype, a.shape[1:])
            if k not in self.meta:
                self.meta[k] = meta
            elif self.meta[k] != meta:
                raise RuntimeError(f"{self.name}/{k} 形状或dtype不一致: "
                                   f"{self.meta[k]} vs {meta}")
        path = self.tmp_dir / f"chunk_{self.name}_{self._seq:06d}.npz"
        np.savez(path, **arrays)
        self.chunk_files.append(path)
        self._seq += 1
        self.buf = {k: [] for k in NPZ_KEYS}
        self.buf_atoms = {"lig": 0, "pk": 0}

    @property
    def has_data(self):
        return self.n_samples > 0


def _write_npy_header(fp, dtype, shape):
    # 新版 numpy 的 write_array_header_1_0 会自带写 magic，旧版不会；
    # 用 BytesIO 探测一次实际行为，保证两种版本下都恰好只有一个 magic。
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf, {"descr": np.lib.format.dtype_to_descr(dtype),
              "fortran_order": False, "shape": tuple(shape)})
    head = buf.getvalue()
    if not head.startswith(b"\x93NUMPY"):
        head = np.lib.format.magic(1, 0) + head
    fp.write(head)


def _stream_blocks(arr, fp, block=1 << 19):
    for s in range(0, arr.shape[0], block):
        fp.write(np.ascontiguousarray(arr[s:s + block]).tobytes())


def assemble_npz(state, out_path):
    """把该切分所有 chunk 流式拼接为官方格式 npz（内存 O(block)，不整库载入）。"""
    state.flush()
    out_path = Path(out_path)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        zi = zipfile.ZipInfo(filename="names.npy", date_time=(1980, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_STORED
        zi.external_attr = 0o600 << 16
        with zf.open(zi, "w", force_zip64=True) as fo:
            arr = np.asarray(state.names)   # '<Uw' 定宽 unicode，非 object，无需 pickle
            _write_npy_header(fo, arr.dtype, arr.shape)
            fo.write(arr.tobytes())
        for key in NPZ_KEYS:
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = 0o600 << 16
            with zf.open(zi, "w", force_zip64=True) as fo:
                dtype, tail = state.meta[key]
                _write_npy_header(fo, dtype, (state.totals[key],) + tail)
                for cf in state.chunk_files:
                    with np.load(cf, allow_pickle=False) as zc:
                        _stream_blocks(zc[key], fo)


def _gaussian_smooth_fallback(hist, sigma, truncate=4.0):
    """scipy.ndimage.gaussian_filter(mode='constant', cval=0) 的纯 numpy 等价实现。"""
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma * sigma))
    k /= k.sum()
    ap = np.pad(hist.astype(np.float64), ((radius, radius), (0, 0)))
    a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, ap)
    ap = np.pad(a, ((0, 0), (radius, radius)))
    a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, ap)
    return a


def gaussian_smooth(hist, sigma):
    if sigma is None or sigma <= 0:
        return hist.astype(np.float64).copy()
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(hist.astype(np.float64), sigma=sigma, order=0,
                               mode="constant", cval=0.0, truncate=4.0)
    except ImportError:
        return _gaussian_smooth_fallback(hist, sigma)


def size_distribution(sizes, smooth_sigma=1.0):
    """复刻官方 get_n_nodes: 配体/口袋节点数联合直方图（可选 gaussian 平滑）。"""
    nl = [a for a, _ in sizes]
    npk = [b for _, b in sizes]
    hist = np.zeros((max(nl) + 1, max(npk) + 1), dtype=np.float64)
    for a, b in sizes:
        hist[a, b] += 1.0
    return gaussian_smooth(hist, smooth_sigma)


def run_conversion(records, out_dir, limit=None, split_map=None,
                   smooth_sigma=1.0, chunk_atoms=1 << 20, print_every=5000):
    """核心入口: 吃 (key_bytes, value_bytes) 迭代器（便于测试注入合成 record）。

    split_map: {int_index: split_name}；None 时全部样本进 train 并取尾部 VAL_COUNT 条
    做 val（仿官方 process_crossdock 从 train 复制 val 的行为，确定性实现）。
    """
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / f".tmp_chunks_{os.getpid()}"
    tmp_dir.mkdir(exist_ok=True)

    synth_val = split_map is None
    states = {}

    def get_state(name):
        if name not in states:
            states[name] = _SplitState(name, tmp_dir, chunk_atoms)
        return states[name]

    deferred = []  # synth_val 模式的尾部滚动缓冲：先进先出挤入 train，余量归 val
    if synth_val:
        get_state("train")
        get_state("val")
    stats = {"read": 0, "ok": 0, "h_removed": 0,
             "skipped": {}, "splits": {}}
    skipped = stats["skipped"]

    def note_skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1

    def feed(item):
        stats["h_removed"] += item[-1]
        payload = item[1:-1]  # (name, lig_x, lig_oh, pk_x, pk_oh, n_lig, n_pk)
        if synth_val:
            if len(deferred) >= VAL_COUNT:
                get_state("train").add(*deferred.pop(0)[1:-1])
            deferred.append(item)
        else:
            get_state(item[0]).add(*payload)

    for key_b, value_b in records:
        stats["read"] += 1
        try:
            key_int = int(key_b.decode())
            idx_name = f"rec_{key_int}"
        except Exception:  # noqa: BLE001
            key_int, idx_name = None, f"rec_{stats['read'] - 1}"

        d = None
        try:
            d = pickle.loads(value_b)
            if not isinstance(d, dict):
                d = None
                note_skip("corrupt_pickle")
        except Exception:  # noqa: BLE001
            note_skip("corrupt_pickle")

        item = None
        if d is not None:
            if split_map is not None:
                target = split_map.get(key_int)
                if target is None:
                    note_skip("not_in_split")
                    target = None
            else:
                target = "train"
            if target is not None:
                try:
                    conv = convert_record(d, idx_name)
                except _Skip as e:
                    note_skip(e.reason)
                else:
                    item = (target,) + conv

        if item is not None:
            feed(item)
            stats["ok"] += 1
            if stats["ok"] % print_every == 0:
                rate = stats["read"] / max(time.time() - t0, 1e-9)
                print(f"[convert] read={stats['read']} ok={stats['ok']} "
                      f"skip={sum(skipped.values())} ({rate:.0f} rec/s)", flush=True)
        if limit is not None and stats["read"] >= limit:
            break

    # 收尾：synth 模式下滚动缓冲余量归位（train 为空则全部回填 train 保证可训）
    if synth_val:
        if states["train"].n_samples == 0:
            while deferred:
                states["train"].add(*deferred.pop(0)[1:-1])
        while deferred:
            states["val"].add(*deferred.pop(0)[1:-1])

    written = []
    for st in states.values():
        st.flush()
        if not st.has_data:
            continue
        assemble_npz(st, out_dir / f"{st.name}.npz")
        written.append(st.name)
        stats["splits"][st.name] = {"samples": st.n_samples,
                                    "atoms_lig": st.atoms_lig,
                                    "atoms_pk": st.atoms_pk}

    # size_distribution.npy：优先 train 统计（官方语义）
    hist_src = None
    for prefer in ("train",) + tuple(states.keys()):
        st = states.get(prefer)
        if st is not None and st.has_data:
            hist_src = st
            break
    if hist_src is None:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError("没有任何有效 record，未生成输出")
    sd = size_distribution(hist_src.sizes, smooth_sigma)
    np.save(out_dir / "size_distribution.npy", sd)

    lines = ["# npz_for_diffsbdd summary",
             f"source records read: {stats['read']}  ok: {stats['ok']}  "
             f"skipped: {sum(skipped.values())}",
             f"skipped breakdown: {skipped}",
             f"hydrogen atoms removed: {stats['h_removed']}",
             f"smooth_sigma: {smooth_sigma}",
             f"ATOM_ENCODER (crossdock_full): {ATOM_ENCODER}",
             f"splits: {stats['splits']}",
             f"size_distribution shape: {sd.shape}"]
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    stats["written"] = [str(out_dir / f"{n}.npz") for n in written]
    return stats


def iter_lmdb_records(path):
    """真实 lmdb 游标迭代（仅超算环境需要 lmdb 包；本地测试直接注入合成字节流）。"""
    import lmdb  # 惰性导入：本地合成数据自测无需安装 lmdb
    env = lmdb.open(path, subdir=os.path.isdir(path), readonly=True,
                    lock=False, readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            for k, v in txn.cursor():
                yield k, v
    finally:
        env.close()


def load_split_map(path):
    """pose_split.pt ({'train': [int...], ...}) -> {int_index: split_name}。

    内容为纯 list[int] 时 PyTorch>=2.6 weights_only 默认也可加载
    （见 DATA_PIPELINE_PLAN.md §6）；值兼容 Tensor（转 tolist）。
    """
    import torch  # 惰性导入：仅超算 diffsbdd 环境需要
    obj = torch.load(path)
    if not isinstance(obj, dict):
        raise ValueError(f"split 文件应为 dict: {path}")
    mapping = {}
    for sname, idxs in obj.items():
        sname = str(sname)
        if hasattr(idxs, "tolist"):
            idxs = idxs.tolist()
        for i in idxs:
            mapping.setdefault(int(i), sname)
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lmdb", required=True,
                        help="TargetDiff 单文件 processed lmdb 路径")
    parser.add_argument("--out-dir", required=True, help="npz 输出目录")
    parser.add_argument("--limit", type=int, default=None,
                        help="只消费前 N 条 record（快速验证测试用）")
    parser.add_argument("--split", default=None,
                        help="可选 pose_split.pt（dict of list[int])；缺省全量进 train+自动 val")
    parser.add_argument("--smooth-sigma", type=float, default=1.0,
                        help="size_distribution 高斯平滑 sigma（官方为 1.0）")
    parser.add_argument("--chunk-atoms", type=int, default=1 << 20,
                        help="流式落盘的原子数阈值")
    parser.add_argument("--print-every", type=int, default=5000)
    args = parser.parse_args()

    if not os.path.exists(args.lmdb):
        print(f"lmdb 不存在: {args.lmdb}", file=sys.stderr)
        return 1
    split_map = None
    if args.split:
        if not os.path.exists(args.split):
            print(f"split 文件不存在: {args.split}", file=sys.stderr)
            return 1
        split_map = load_split_map(args.split)
        print(f"已加载 split 映射: {len(split_map)} 条索引", flush=True)

    try:
        stats = run_conversion(
            iter_lmdb_records(args.lmdb), args.out_dir, limit=args.limit,
            split_map=split_map, smooth_sigma=args.smooth_sigma,
            chunk_atoms=args.chunk_atoms, print_every=args.print_every)
    except RuntimeError as e:
        print(f"转换失败: {e}", file=sys.stderr)
        return 1

    print(f"\n=== 完成 ===\n读入 {stats['read']} 条，成功 {stats['ok']} 条，"
          f"跳过 {sum(stats['skipped'].values())} 条: {stats['skipped']}")
    print(f"剔除氢原子 {stats['h_removed']} 个；耗时 {stats['elapsed_sec']}s")
    for name, info in stats["splits"].items():
        print(f"  {name}: {info['samples']} 样本 "
              f"(lig {info['atoms_lig']} 原子 / pocket {info['atoms_pk']} 原子)")
    for p in stats["written"]:
        print(f"  输出: {p}")
    print(f"  输出: {Path(args.out_dir) / 'size_distribution.npy'}")
    print("下游: DiffSBDD datadir 指向该目录即可训练"
          "（train.py 会读取 size_distribution.npy）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
