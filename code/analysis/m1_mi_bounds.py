#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G6' M1: 复跑冻结探针 + dump predict_proba + I(Z;Y) 下界。

用法: python3 m1_mi_bounds.py [logistic|mlp|all] [T1p,T2pb]
零改动: 模型/split/种子/标准化复用 G5/probe 冻结实现; 仅 dump 与互信息读数。
口径: CE/Fano 均为 H(Y|Z) 上界 → I 下界; 平凡上界 I<=H(Y)。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2] / "data"
PROBE = Path(__file__).resolve().parent / "g5_probe"  # probe code lives in code/analysis/g5_probe/
ANNO = REPO / "g5" / "anno"
OUT = REPO / "g6" / "probe_dump"
sys.path.insert(0, str(PROBE))

from features import Standardizer  # noqa: E402
from loaders import (  # noqa: E402
    build_task_dataset, load_split, load_t2_labels, load_vectors,
)
from metrics import _ClusterIndex, bootstrap_seed  # noqa: E402
from models import make_probe  # noqa: E402

SEEDS = [20260921, 20260922, 20260923]
B = 10000
EPS = 1e-12


def h_binary(e: float) -> float:
    if e <= 0.0 or e >= 1.0:
        return 0.0
    return float(-(e * np.log2(e) + (1.0 - e) * np.log2(1.0 - e)))


def empirical_H(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log2(p)).sum())


def fano_ub(e: float, k: int) -> float:
    return float(h_binary(e) + e * np.log2(max(k - 1, 1)))


def mi_bounds(H: float, ce: float, e: float, k: int) -> dict:
    fano = fano_ub(e, k)
    h_ub = min(ce, fano)
    i_L = H - h_ub
    return {
        "H_Y_bits": H, "CE_bits": ce, "error_rate": e, "K": k,
        "fano_H_ub_bits": fano,
        "I_L_from_CE": H - ce, "I_L_from_Fano": H - fano,
        "I_L_tight": i_L, "I_trivial_ub": H,
        "I_L_over_H": (i_L / H) if H > 0 else float("nan"),
    }


def run_one(task, ds, model_name, dump_dir):
    std = Standardizer().fit(ds.X_train)
    Xtr, Xte = std.transform(ds.X_train), std.transform(ds.X_test)
    k = int(ds.n_classes)
    cfg_mlp = {"hidden_units": 64, "lr": 1e-3, "weight_decay": 1e-4,
               "batch_size": 256, "epochs": 300}
    cfg_log = {"C": 1.0, "class_weight": "balanced", "max_iter": 1000}
    probe = make_probe(model_name, n_in=Xtr.shape[1], n_classes=k,
                       seed=int(ds.seed), mlp_cfg=cfg_mlp, logistic_cfg=cfg_log)
    print(f"[fit] {task} {model_name} s{ds.seed} Xtr={Xtr.shape}", flush=True)
    t0 = time.time()
    probe.fit(Xtr, ds.y_train)
    fit_s = time.time() - t0
    print(f"[fit-done] {task} {model_name} s{ds.seed} {fit_s:.1f}s", flush=True)
    proba = np.clip(probe.predict_proba(Xte), EPS, 1.0)
    pred = proba.argmax(axis=1)
    yte = np.asarray(ds.y_test, dtype=np.int64)
    np.savez_compressed(
        dump_dir / f"proba_{model_name}_s{ds.seed}.npz",
        proba=proba.astype(np.float32), y_true=yte, y_pred=pred.astype(np.int64),
        cluster=np.asarray(ds.cluster_test).astype("U64"),
        labels=np.asarray(list(ds.labels), dtype="U64"),
    )
    p_clip = proba / proba.sum(axis=1, keepdims=True)
    nll = -np.log2(p_clip[np.arange(len(yte)), yte])
    err_i = (pred != yte).astype(np.float64)
    H = empirical_H(yte)
    ce = float(nll.mean())
    err = float(err_i.mean())
    bounds = mi_bounds(H, ce, err, k)

    ci_idx = _ClusterIndex(ds.cluster_test)
    mi_seed = int(bootstrap_seed(int(ds.seed), task, model_name, "ci")) + 991
    rng = np.random.Generator(np.random.PCG64(mi_seed))
    n_cl = len(ci_idx.order)
    stats_L = np.empty(B)
    for b in range(B):
        idx = ci_idx.gather(rng.integers(0, n_cl, size=n_cl))
        if len(idx) == 0:
            stats_L[b] = np.nan
            continue
        Hb = empirical_H(yte[idx])
        ceb = float(nll[idx].mean())
        eb = float(err_i[idx].mean())
        stats_L[b] = Hb - min(ceb, fano_ub(eb, k))
    stats_L = stats_L[np.isfinite(stats_L)]
    lo, hi = (np.quantile(stats_L, [0.025, 0.975]) if len(stats_L)
              else (float("nan"), float("nan")))
    rec = []
    for c in range(k):
        m = yte == c
        rec.append(float((pred[m] == c).mean()) if m.any() else float("nan"))
    bounds.update({
        "I_L_tight_ci_low": float(lo), "I_L_tight_ci_high": float(hi),
        "acc": float(1.0 - err), "balanced_acc": float(np.nanmean(rec)),
        "recalls": rec, "n_test": int(len(yte)), "n_train": int(len(ds.y_train)),
        "n_test_clusters": int(n_cl), "fit_seconds": round(float(fit_s), 3),
        "task": task, "model": model_name, "seed": int(ds.seed),
        "labels": list(ds.labels), "status": "ok",
    })
    print(f"[MI] {task} {model_name} s{ds.seed} acc={bounds['acc']:.4f} "
          f"bacc={bounds['balanced_acc']:.4f} I_L={bounds['I_L_tight']:.4f} "
          f"CI=[{lo:.4f},{hi:.4f}] CE={bounds['CE_bits']:.4f} "
          f"Fano={bounds['fano_H_ub_bits']:.4f} H={H:.4f}", flush=True)
    return bounds


def main() -> int:
    models = ["logistic", "mlp"]
    tasks_want = ("T1p", "T2pb")
    if len(sys.argv) > 1 and sys.argv[1].lower() in ("logistic", "mlp"):
        models = [sys.argv[1].lower()]
    if len(sys.argv) > 2:
        tasks_want = tuple(t.strip() for t in sys.argv[2].split(",") if t.strip())
    tag = ",".join(models)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, meta = load_vectors(
        "vectors/vectors_main.npy",
        "vectors/sidecar.csv",
        annotate_from=str(ANNO / "anno_master.csv"),
    )[:2]
    splits = {s: load_split(str(ANNO / f"split_{s}.csv")) for s in SEEDS}
    t2_labels = load_t2_labels(str(ANNO / "t2_labels.csv"))
    print(f"loaded X={X.shape} models={models} tasks={tasks_want}", flush=True)

    results = {}
    for task in tasks_want:
        dump_dir = OUT / task
        dump_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for seed in SEEDS:
            ds = build_task_dataset(
                task, X, meta, splits[seed], descriptors=None,
                seed=seed, t2_labels=t2_labels,
            )
            for model_name in models:
                rows.append(run_one(task, ds, model_name, dump_dir))
                partial = {
                    "meta": {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                             "status": "partial", "models": models},
                    "tasks": {task: {"rows": rows}},
                }
                (OUT / f"mi_bounds.partial_{tag}.json").write_text(
                    json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8")
        results[task] = {"task": task, "rows": rows}

    out = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_s": round(time.time() - t0, 1),
            "caliber": ("I_L = H(Y)-min(CE, Fano_ub); CE and Fano both upper-bound "
                        "H(Y|Z); trivial ub I<=H(Y)"),
            "B": B, "seeds": SEEDS, "models": models,
            "mi_bootstrap_seed_rule": "bootstrap_seed(seed,task,model,'ci')+991",
        },
        "tasks": results,
    }
    path = OUT / f"mi_bounds_{tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
