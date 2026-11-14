import json
import numpy as np

BASE = "data/g5b"
CKS = ("2021", "2022", "2023")
TASKS = ("T1p", "T2pb", "T3pb")
MODELS = ("logistic", "mlp")

data = {}
for ck in CKS:
    j = json.load(open(BASE + "/probe_results_ckpt" + ck + "/results.json",
                     encoding="utf-8"))
    for task in TASKS:
        for m in MODELS:
            s = j["tasks"][task][m]
            data[(ck, task, m)] = {"acc_mean": s["acc_mean"],
                                   "ci_low": s["ci_low_mean"],
                                   "ci_high": s["ci_high_mean"],
                                   "per_seed": [(r["seed"], r["acc"],
                                                 r["ci_low"], r["ci_high"])
                                                for r in s["per_seed"]]}

summary = {}
print("=== B2 跨 ckpt 汇总(每任务每模型: 3 ckpt 的 acc_mean 均值±std, ddof=0) ===")
for task in TASKS:
    for m in MODELS:
        vals = [data[(ck, task, m)]["acc_mean"] for ck in CKS]
        mean = float(np.mean(vals))
        std = float(np.std(vals))
        summary.setdefault(task, {})[m] = {
            "per_ckpt_acc_mean": {ck: data[(ck, task, m)]["acc_mean"] for ck in CKS},
            "per_ckpt_ci": {ck: [data[(ck, task, m)]["ci_low"],
                                 data[(ck, task, m)]["ci_high"]] for ck in CKS},
            "cross_ckpt_mean": mean, "cross_ckpt_std": std}
        print(task, m, "per_ckpt=", [round(v, 4) for v in vals],
              "cross_mean=%.4f" % mean, "cross_std=%.4f" % std)

print("")
print("=== B3/C 机械预检读数(仅报数, 判定归人工复核) ===")
mech = {}
for ck in CKS:
    for m in MODELS:
        chem = data[(ck, "T1p", m)]["acc_mean"] - 1.0 / 3.0
        kina = data[(ck, "T2pb", m)]["acc_mean"] - 0.5
        ci_low = data[(ck, "T2pb", m)]["ci_low"]
        ci_high = data[(ck, "T2pb", m)]["ci_high"]
        mech[ck + "/" + m] = {"chem_signal_T1p_minus_1_3": round(chem, 4),
                              "kinase_signal_T2pb_minus_0_5": round(kina, 4),
                              "direction_ok_chem_gt_kinase": bool(chem > kina),
                              "t2pb_ci_low_gt_0_55": bool(ci_low > 0.55),
                              "t2pb_ci_high_lt_0_55": bool(ci_high < 0.55)}
        print(ck, m, "chem=%.4f kinase=%.4f direction_ok=%s" %
              (chem, kina, chem > kina),
              "| T2pb CI=[%.4f,%.4f] lower>0.55=%s upper<0.55=%s"
              % (ci_low, ci_high, ci_low > 0.55, ci_high < 0.55))
by_model = {m: all(mech[ck + "/" + m]["direction_ok_chem_gt_kinase"]
                   for ck in CKS) for m in MODELS}
print("方向判定(每模型跨3ckpt全一致):", by_model,
      "| 双模型一致:", by_model["logistic"] == by_model["mlp"])

out = BASE + "/cross_ckpt_summary.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump({"per_task_model": summary, "mechanical_readings": mech,
               "direction_by_model": by_model,
               "direction_consistent_across_models":
                   by_model["logistic"] == by_model["mlp"],
               "DRAFT": True}, f, ensure_ascii=False, indent=2)
print("写入:", out)