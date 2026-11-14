# G5 探针管线(D3–D6)· 代码交付与合成数据自测

> **状态(2026-09-22 深夜,修订6 适配后)**:可运行代码 + 单元/集成自测全部通过(**49/49 断言,ALL GREEN,exit=0**,B=10000 实测 99.5s)。
> **真实向量尚未落盘**(D2 提取进行中,产出 data/g5/vectors/);冻结标注/split 已就绪(data/g5/anno/),实际运行另行安排。
> 判定产出一律标注 **DRAFT,仅供人工复核,非最终判定**。

## 0. 修订5(定稿裁定)适配更新 · 2026-09-22 晚

R5-1/R5-2 以替代任务口径生效(判据常量、随机水位、模型、统计口径零改动,R5-5):

- **T1p(R5-1,已实现并测试)**:三分类 = `{other_rtk, non_rtk_kinase, non_kinase}`(family_table 既有标签原样使用);FGFR* 结构性退出(R5-4:654 实例单 cluster、FGFR3 零实例、FGFR4 n=7),排除计数在 `results.exclusions` 的 `fgfr_structurally_excluded_R5_4` 上报。H1 门槛(≥0.80)原样适用。
- **T2p/T3p(R5-2/R5-3,显式阻断)**:R5-2 机械入选规则严格口径执行后达标家族 **0/4(HALT)**,等方案层裁定;尝试运行即抛 `BlockedTaskError`(含证据指针),绝不静默降级或放宽。证据:`D0_D1_freeze_addendum.md`、`family2_table.halt_evidence.json`。
- **原 T1/T2/T3 代码路径保留**作预注册记录(合成自测仍覆盖,证明管线机制正确)。
- **输入 schema 按冻结产物实测泛化**:split 主键 = `protein_filename`(实测冻结 schema)或 `pocket_idx`,侧列 = `split` 或 `side`;旁列核心列 = idx/protein_filename/uniprot/family_label/cluster_id(§A7 其余列存在即透传,缺失不阻断)。
- **新 CLI**:`--vectors-npy / --sidecar-csv / --descriptors-csv / --split-dir` 显式路径(只读消费 data/g5/vectors/ 与 data/g5/anno/,不移动不复制任何冻结文件)。
- Δ' = T1p − T2p 的配对统计逻辑已就绪,待 T2p 解锁自动产出。

## 0.5 修订6(第二轮定稿裁定 A')适配 · 2026-09-22 深夜

- **T2pb(R6-1,已实现并测试)**:二分类 {TK, ST_KINASE},随机水位 **0.5**。消费数据侧已冻结的 t2_labels.csv(权威列 t2_class ∈ {TK, ST_KINASE, EXCLUDED};join 键 protein_filename,兼容 pocket_idx/idx;列名变体 t2p_label/label/class 容错)。**EXCLUDED(两集之外)按冻结口径排除并计数** exclusions.t2_excluded_not_in_two_sets_R6_1。实测支持 TK 8919 / ST_KINASE 18742。
- **T3pb(R6-3,已实现并测试)**:同 T2pb 任务,特征 = descriptors.csv 的 3 维理化列(volume/疏水 SASA/净电荷);**pid 列不用于 T2''**。
- **T4(R6-4,已实现并测试)**:全原子(vectors_t4.npy)vs 512 截断,类别挂 T1p(R5-1 三分类);产出 delta_t4 = acc(全原子) − acc(截断)(独立 bootstrap,口径同 Δ)。
- **R6-2 门槛已预注册进 config**(先于任何真实运行):criteria.t2p = 盲区 CI 上界<0.55 / 可分 CI 下界>0.65 / 带内=中间态 / 跨槛=无法判定(D5);随机水位 0.5;verdict 机械块 apply_verdict_constants(block="t2p") 四分支经单测验证。
- 标签表交付前 T2pb/T3pb 保持 BlockedTaskError;T2p/T3p(R5-2 四家族)保持阻断作记录。
- 合成自测 bundle 增产 t2_labels.csv + vectors_t4.npy,split 改用实测冻结 schema(protein_filename 主键 + split 列名),49 断言全绿。

真实数据 R6 端到端命令(待向量落盘后运行):--tasks T1p,T2pb,T3pb,T4 --t2-labels-csv <冻结 t2_labels.csv> --vectors-t4-npy <vectors_t4.npy>,其余同下。

真实数据 T1p 运行命令(待向量落盘后运行):

```bash
python3 run_probes.py --data-dir <工作基目录> --out-dir <输出目录> --tasks T1p \
  --vectors-npy data/g5/vectors/vectors_main.npy \
  --sidecar-csv data/g5/vectors/sidecar.csv \
  --split-dir data/g5/anno
```


## 1. 预注册依据(判据常量出处,零改动)

| 判据 | 常量 | 出处 |
|---|---|---|
| H1:T1 跨家族 3 类 | balanced acc ≥ **0.80** | 方案 §1(G5_表示判别探针实验方案_2026-09-21.md) |
| H2:盲区 | T2 95%CI 上界 < **0.35**(随机水位 25%) | 方案 §1 |
| H3:中间态 | T2 CI 落在 **0.35–0.60** | 方案 §1 |
| H2':情形B | T2 95%CI 下界 > **0.60** | 方案 §1(D5:触发即停止叙事写作,报定稿裁定) |
| CI 跨门槛 | 「无法判定」 | 方案 §1 / 冻结文档 §D5 |
| 主图 | Δ = T1 − T2 ± 95%CI,预期 > 40pp(预期值,非门槛) | 方案 §1 |
| 种子 | {20260921, 20260922, 20260923} | 冻结文档 §C3 |
| bootstrap | cluster 级,B=10000,95% percentile | 冻结文档 §D3 |
| 弱容量 | logistic(C=1.0,balanced,max_iter=1000)+ 单隐层 MLP(64,ReLU,Adam lr=1e-3,wd=1e-4,batch 256,固定 300 epoch,无早停) | 冻结文档 §D2 + 修订1(MLP=numpy 手写) |

实现层协议全文映射:**G5_协议补充冻结_2026-09-22.md** §C/§D;修订 1/2/3 已全部登记于
config.json 的 provenance(修订3 仅影响 D0 标注粒度与 D1 清单源头,探针侧零代码影响)。

## 2. 运行环境与依赖(实测版本)

- WSL Ubuntu-24.04,**系统 python3 3.12.3**(未建 venv、未动 conda)。
- pip install --user(PEP 668:Ubuntu 24.04 需追加 --break-system-packages,安装范围仍限于
  ~/.local 用户站点,未触碰系统 dist-packages):

```bash
python3 -m pip install --user --break-system-packages numpy scikit-learn matplotlib
```

- 实测版本:**numpy 2.4.6 / scikit-learn 1.9.1 / matplotlib 3.11.2**(scipy 1.17.1、joblib 1.6.0
  等为 sklearn 依赖随装)。
- 环境偏差登记:pypi 清华镜像当日返回 403,本次安装改用官方索引 pypi.org(包与版本不变,随
  env_report 纪律披露)。

## 3. 文件清单

| 文件 | 职责 |
|---|---|
| config.json | 判据常量 + 种子 + 模型超参 + 输入契约(与冻结文档逐条一致,附四份文档 sha256) |
| loaders.py | 输入读取(向量/旁列/描述子/split)+ 泄漏红线硬断言(同 cluster 同侧、同 UniProt 同侧、标注一致性) |
| features.py | 标准化(仅 fit 于 train 侧)+ T3 描述子装配(§D1 顺序 7 维) |
| models.py | sklearn logistic + numpy 手写 MLP(前向/反向/Adam 手写,随机性全部来自冻结种子) |
| metrics.py | balanced accuracy + cluster 级 bootstrap CI(B=10000)+ Δ 独立 bootstrap + 混淆矩阵平均 + 机械判定函数 |
| run_probes.py | 主入口:T1/T2/T3 × {logistic, mlp} × 3 种子 → results.json / results_T*.csv / fig_gap.png / verdict_draft.json;含 §D4 1v1 兜底 |
| test_synthetic.py | 合成数据自测(强信号/零信号/loader 断言/CI 覆盖/端到端集成) |

## 4. 运行命令

```bash
# 自测(约 55 s,含 B=10000 管线集成;输出到 data/g5/probe_test/)
cd .
python3 test_synthetic.py                 # --quick 为 B=2000 快速验证档

# 真实数据(待数据目录就绪后)
python3 run_probes.py --data-dir <vectors/split 所在目录> \
                      --out-dir <输出目录> \
                      [--tasks T1,T2,T3] [--models logistic,mlp] [--B 10000]
```

## 5. 输入契约(读取接口,由提取/标注步骤产出)

- `vectors.npy`:float32 (N, 256),行序 = 旁列 idx 升序(修订1 的 .npy 镜像)。
- `vectors_meta.csv`:必含列 `idx, protein_filename, src_pdb, rec_chain, uniprot, family_label, cluster_id, n_atoms_raw, n_atoms_used`。
- `descriptors.csv`:必含列 `idx, volume_A3, hydrophobic_sasa_A2, net_charge, pid_FGFR1, pid_FGFR2, pid_FGFR3, pid_FGFR4`(§D1 顺序)。
- `split_<seed>.csv`(seed ∈ {20260921, 20260922, 20260923}):必含列 `pocket_idx, cluster_id, family_label, side∈{train,test}`;**只消费冻结 split,代码不提供任何重切接口**。

loader 行为:idx 重复/错位、维度≠256、非有限描述子、side 非法值、同 cluster 或同 UniProt
跨侧、split 与旁列标注不一致 → 一律抛 `SplitIntegrityError`,不静默降级;ambiguous/unmapped
口袋按 §B3 排除并计数报告。

## 6. 输出契约

- `results.json`:meta(版本/输入 sha256/口径注记)+ 三级支持度(口袋/cluster/UniProt)+ 逐
  (种子,任务,模型)读数 + 3 种子聚合 + Δ + §D4 补充 + 排除计数。
- `results_T{1,2,3}.csv`:逐(种子,模型)balanced acc、CI 端点、逐类 recall、支持度。
- `fig_gap.png`:主图,Δ = T1 − T2 ± 95%CI(T1/T2 门槛线标注;环境无 CJK 字体时自动回退英文标签)。
- `verdict_draft.json`:**仅按 §1 常量机械落判**。规则序:①T1<0.80 → 管线问题,判定不适用;
  ②T2 CI 上界<0.35 → 盲区;③下界>0.60 → 情形B;④CI 全落 0.35–0.60 → 中间态;⑤其余 →
  无法判定(D5)。多模型判定不一致时 overall=divergent_across_models,不擅自合并。

## 7. 实现层注记(冻结规格沉默处的选择,均已写进 results.json 口径注记)

1. **3 种子 CI 汇总口径**:逐种子各自 bootstrap CI,汇总报 CI 端点均值,同时报 min/max 包络
   (results.json 含 per_seed 全量)。
2. **Δ 口径**(§D3 注记):T1/T2 test 集不同,T1/T2 各自独立 bootstrap,Δ 分布由两条独立链相
   减,**非配对**。
3. **MLP weight_decay 语义**:L2 并入梯度(torch optim.Adam 同名参数语义);MLP 不做类权重
   (规格仅对 logistic 规定 balanced)。
4. **bootstrap 随机性**:每个读数的种子由 (split种子, 任务, 模型, 用途) 确定性派生,重跑完全一致。
5. balanced accuracy = macro recall,仅计 test 侧有支持的类(bootstrap 重采样丢类时同样剔除);
   与 sklearn balanced_accuracy_score 在两侧类别齐全时逐例一致(自测断言 01)。
6. §D4 兜底只对 FGFR 亚型任务(T2/T3)触发;T1 是跨家族粗分组,不适用逐对补充。
7. 标准化零方差维 scale 置 1;模型只接收标准化后特征,统计量仅来自 train 侧。
8. numpy MLP 初始化 He-normal,洗牌与初始化共用一个 PCG64(seed) 流;同种子逐参数可复现(自测断言 05)。

## 8. 自测报告(合成数据,2026-09-22 实测)

完整报告:`data/g5/probe_test/selftest_report.{json,txt}`(49 断言全过,含修订5 T1p 与修订6 T2pb/T3pb/T4/判定块检查)。

- **强信号**:T1 acc logistic 0.954 / mlp 0.962(随机水位 1/3);T2 acc 1.000 / 0.958
  (随机水位 0.25);机械判定 = case_B(CI 下界 > 0.60),DRAFT=True。
- **零信号**:T1 0.294/0.287、T2 0.333/0.212,均落随机水位;T2 CI 覆盖 0.25;
  判定机械停在 pipeline_failed_T1,**绝不误触发情形B**。
- **泄漏断言**:同 cluster 跨侧 / 同 UniProt 跨侧 / 标注不一致 / side 非法 → 全部正确抛错。
- **bootstrap**:CI 覆盖自身点估计;真值 0.80 的 Monte-Carlo 覆盖率 0.967(120 实验);
  同种子完全可复现。
- **§D4 路径**:合成 FGFR4 test 支持 8 < 10 → 自动触发 1v1 补充(T2/T3 × 2 模型 × 6 对)。
- **修订5 检查**:T1p 标签映射/未知名抛错/T2p 阻断;T1p 端到端强信号 1.000/0.903、零信号 0.299/0.229(随机水位 1/3);FGFR 排除计数 328 精确上报。
- **修订6 检查**:T2pb 强信号 1.000/0.979、零信号 0.515/0.502(CI [0.432,0.602] 覆盖 0.5);T3pb 3 维描述子强信号 1.000/0.979、零信号约 0.5;T4 挂 T1p 类强信号 1.000/0.917、零信号约 1/3,Δt4 已产出;EXCLUDED 排除计数 368 上报;R6-2 判定块四分支单测全过。

## 9. 实现边界

MLP 为 numpy 手写(修订1),全程无 torch/GPU 依赖。
