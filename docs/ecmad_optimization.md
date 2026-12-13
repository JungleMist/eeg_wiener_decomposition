# ECMAD 自适应分类框架（Phase 0–6）

本文档描述 Dataset-adaptive ECMAD-XGBoost Classification Framework 的模块、
配置、运行方式与数据隔离规则。所有实验默认使用 ERP-CORE Flankers（ERN）数据。

## 模块结构

```text
eeg_bg/input_selection/
├── flanker.py       数据集适配、7 phase × 2 branch 特征缓存、受试者级划分
├── selection.py     独立 / 共享 phase+branch 搜索、折内胜率、phase 曲线
├── fusion.py        等权、硬选择、幂函数、显著性门控、置信度、OOF 与正则化融合
├── statistics.py    受试者级配对 Bootstrap、Holm 校正、权重分布
├── joint_search.py  Top-K 联合候选与融合权重搜索
└── evaluation.py    XGBoost 折内拟合、OOF、阈值、指标、校准与绘图
```

连续 EEG 的[通用分类器](ecmad_input_selection.md)和 Flankers 共用概率融合函数，
各自保留原有的标签单位、候选搜索和划分方式。

## 数据与特征

每位受试者只读取一次 ERN 记录：

1. ERP-CORE 事件配对、仅保留正确反应试次、共享伪迹掩码；
2. Raw 数据按 7 个 phase gate（0.02、0.05、0.1、0.3、0.5、1、π）执行
   unprotected phase-gated ECMAD，得到 specific 与 coherent 分支；
3. 对 raw / specific / coherent 三种波形分别提取两个独立特征族：
   - power：30 通道 × 5 频带 × {相对功率, log10 功率} = 300 维；
   - connectivity：12 对同源电极 × 5 频带 × {coherence, PLV} = 120 维；
4. combo 由同族 specific 与 coherent 特征拼接得到，不做额外缓存。

缓存位于 `<results_dir>/features/<subject>.npz`，指纹覆盖源文件、预处理、
ECMAD 参数、phase 列表与特征参数；指纹变化时拒绝复用旧缓存。

旧 ds003478 的连续窗缓存使用 19 通道/20 秒窗和混合特征布局，与本题的
30 通道试次级 power/connectivity 布局不兼容，因此 Flankers 框架建立独立缓存；
框架内部 Phase 1 的候选 OOF 预测会被 Phase 2–5 与 Nested CV 直接复用，
不重复训练已评价过的候选模型。

## 划分协议

- 20% 受试者锁定为 Holdout，其余为 Development；
- Development 按受试者分成 3 折用于主搜索（`selection.folds`）；
- Phase 6 使用 Development 内的 5 折外层 × 3 折内层 Nested CV；
- 任何折的训练、候选选择、融合权重、阈值均不接触对应验证受试者。

## 配置

| 文件 | 用途 |
|---|---|
| `configs/adaptive_fusion.yaml` | 父配置：数据、7 phase、融合默认参数 |
| `configs/baseline_config.yaml` | Phase 0：四 phase、独立搜索、等权融合 |
| `configs/joint_search.yaml` | Phase 5：Top-K 联合搜索 |
| `configs/nested_cv.yaml` | Phase 6：Nested CV 与消融 |

融合参数位于 `selection.fusion`：

```yaml
selection:
  fusion:
    strategy: gated_power_law
    tau: 0.1                   # 弱管线权重降到 0 的 AUROC 差阈值
    gamma: 2.0                 # 非线性幂指数
    effect_threshold: 0.01     # 置信度融合的最小实际效应量
    regularization: 0.05       # 正则化 OOF 的先验强度
    grid_size: 101             # 权重网格
```

Phase 2 默认使用 `gated_power_law`。令 d 为两管线开发集各折平均 AUROC 的绝对差。
两管线持平时等权。d ≥ τ 或受试者配对 bootstrap 的差值 95% 区间排除零且方向一致时，
仅使用较高 AUROC 的管线。其他情况下弱管线权重为 `0.5 × (1 − (d / τ)^γ)`，γ > 1。
区间只用于开发集决策，未校正候选选择偏差。

`power_law` 仅按差值加权。幂函数现已改为先慢后快，使用同一函数的
`confidence_power_law` 和 `regularized_oof` 先验也受影响。重跑时应使用新输出目录。
其余策略包括 `equal`、`hard`、`oof_search`。Phase 6 新增 M10 检验门控规则，
原有 M9 对 M3 的主比较保持不变。

## 运行

```bash
# 全流程（准备 → 基线 → 搜索 → 融合 → 联合 → Nested CV → 报告）
conda run --no-capture-output -n eeg_pipeline python \
  scripts/run_ecmad_input_selection.py all --workers 16 --threads 4

# 单阶段
python scripts/run_ecmad_input_selection.py prepare --workers 16
python scripts/run_ecmad_input_selection.py baseline --repro-check
python scripts/run_ecmad_input_selection.py search
python scripts/run_ecmad_input_selection.py fusion
python scripts/run_ecmad_input_selection.py joint
python scripts/run_ecmad_input_selection.py nested
python scripts/run_ecmad_input_selection.py report

# 辅助分析
python scripts/analyze_selection.py
python scripts/run_ablation.py
python scripts/run_cross_dataset.py
```

## 产物

| 目录 | 主要文件 |
|---|---|
| `baseline/` | `baseline_config.yaml`、`splits.csv`、`leaderboard.csv`、`development_oof.csv`、`baseline_metrics.json`、`baseline_report.md` |
| `phase1/` | `leaderboard.csv`、`selection.json`、`phase_performance.csv/.png`、`branch_heatmap.png` |
| `phase2/` | `fusion_weights.json`、`fusion_curve.png`、`fusion_comparison.csv`、`model.joblib` |
| `phase3/` | `paired_auc_statistics.json`、`bootstrap_weights.csv`、`weight_uncertainty.png`、`sensitivity_analysis.csv` |
| `phase4/` | `weight_search.csv`、`weight_auroc_curve.png`、`complementarity.json`、`calibration_metrics.json`、`fusion_ablation.csv` |
| `phase5/` | `joint_leaderboard.csv`、`joint_heatmap.png`、`topk_sensitivity.csv`、`joint_selection.json` |
| `phase6/` | `nested_cv_results.csv`、`outer_oof_predictions.csv`、`ablation_results.csv`、`selection_stability.csv`、`weight_stability.csv`、`statistical_comparison.csv`、`final_metrics.json`、`final_report.md`、`cross_dataset_results.csv` |

## ECMAD 候选集成优化（legacy 特征库）

`scripts/optimize_erpcore_flanker_ecmad.py` 在现有 330 维 ECMAD 特征、
冻结 XGBoost 参数、相同受试者划分与五折测试集成下，把单候选选择替换为
验证锚定的等权集成：

- 成员：4 个 phase 的 `specific` 与 `combo`，共 8 个候选；
- 排除：全部 `coherent`（开发集 AUROC 0.519–0.543，均低于 Raw 0.564）；
- 权重：等权；阈值：0.5；不做 Holdout 调参。

结果（同一 8 名 Holdout 受试者）：

| 方法 | validation AUROC | Holdout AUROC | validation 增益 | Holdout 增益 |
|---|---|---|---|---|
| Raw | 0.5637 | 0.5811 | 0 | 0 |
| 现有单候选 | 0.5776 | 0.5926 | +0.0138 | +0.0115 |
| 优化集成 | 0.5817 | 0.6017 | +0.0180 | +0.0205 |

产物位于 `results/erpcore_flanker_ecmad_optimized/`。优化相对现有方法的
+0.0091 未达统计显著；Holdout 在方法探索阶段被观察，确认性验证需要独立队列。

## 冻结模型推理

Phase 2 的 `model.joblib` 保存所选策略的模型和冻结权重，Phase 5 的
`joint_model.joblib` 对应独立的联合搜索实验。以下命令使用 Phase 2 模型。

```bash
conda run --no-capture-output -n eeg_pipeline python \
  scripts/run_ecmad_input_selection.py predict \
  --bundle results/erpcore_flanker_adaptive/phase2/model.joblib \
  --recording ~/Data/ERP_CORE/sub-002/eeg/sub-002_task-ERN_eeg.set
```

推理只重算模型包中两个选中候选所需的 phase/branch 特征，不读取 `splits.csv`、
`development_oof.csv` 或 Holdout 标签；输出 power 概率、connectivity 概率、
加权融合概率、冻结阈值和二元判定。

## 评价口径

- 候选选择：各验证折 AUROC 的均值（与旧基线一致）；
- 融合权重：开发集 OOF 上同一口径的 AUROC 差；
- 配对统计：按受试者整簇重采样的 paired Bootstrap，保留两个管线的配对关系；
  `paired_subject_bootstrap(..., strata=...)` 支持受试者级标签的分层重采样，
  `stratify_classes=True` 实现按类别分层的受试者级重采样。Flankers 每名受试者
  同时贡献两类试次，主分析使用整簇重采样以保留同一受试者跨类别的预测配对；
  类别分层重采样保留给受试者只有单一类别标签的数据集；
- 多重比较：Holm 校正；主要终点在 Phase 6 预注册为 M9 vs M3；
- 概率质量：Brier、Log Loss、ECE；Platt 校准器只在开发集 OOF 上拟合。

## 数据隔离规则

1. 所有 phase/branch 选择、融合权重、阈值与校准器只使用开发集；
2. Holdout 仅在模型与权重冻结后读取；
3. Phase 2–5 的 Holdout 数字为描述性，不用于挑选最终方法；
4. 最终方法在查看 Holdout 前预指定为 M9；确认性估计来自 Nested CV；
5. 不删除负向或不显著结果。

## 研究指标

| 指标 | 计算 |
|---|---|
| ECMAD Gain | Adaptive ECMAD AUROC − Adaptive Raw AUROC |
| Independence Gain | Independent AUROC − Shared AUROC |
| Adaptive Fusion Gain | 自适应融合 AUROC − 等权融合 AUROC |
| Complementarity Gain | 融合 AUROC − 最强单管线 AUROC |
| Joint Search Gain | Joint AUROC − Independent AUROC |
| Selection Stability | 外层折中 phase/branch 的选择频率 |
| Weight Stability | 外层折融合权重的均值、标准差与范围 |

Gain 均在未参与该折优化的数据上计算，并给出受试者级配对区间。
