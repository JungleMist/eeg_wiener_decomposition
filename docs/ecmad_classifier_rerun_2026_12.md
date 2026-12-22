# ECMAD 分类器四数据集重跑（2026-12）

本文件索引 2026-12-13 启动的 ECMAD 分类器与四种 XGBoost 基线（含 xDAWN）的统一重跑。
逐数据集指标、逐折预测、融合表和统计检验在各 run 目录；跨数据集汇总由
`scripts/build_ecmad_classifier_comparison.py` 生成到
`results/ecmad_classifier_benchmark/report.md`。两线融合同时报告统计学显著性
加权（`gated_power_law`）与等权（`equal`）两种策略，等权结果另写入
`results/ecmad_classifier_benchmark/fusion_equal_all.csv` 和
`fusion_equal_contrasts_all.csv`。

## 统一协议

1. **保护带与幅值上限关闭**：ECMAD 与常规 MWF 均为
   `protected_band_hz=null`、`filter_magnitude_threshold=null`、
   `coherent_gate_enabled=false`，候选只由相干门限 0.15 与相位门决定。
2. **只搜索 coherent 与 specific**：7 个相位门
   （0.02、0.05、0.1、0.3、0.5、1.0、π rad）× {specific, coherent}；
   raw 与 combo 不参与 ECMAD 搜索。
3. **MDD 导联组方案**：只保留出现在 MDD（ds003478）四组中的导联，
   基线使用完全相同的导联。
   - TUEP/TUAB：19 导（四组 7/6/5/5）。
   - ds004584：Pz 为参考电极，18 导。
   - ERP-CORE Flankers：P7/P8 映射为 T5/T6，T3/T4 未记录，17 导。
4. **单线与两线融合**：power 线（每导联 5 频带相对功率与 log10 功率）与
   connectivity 线（同源电极对相干/PLV）各自训练、各自报告；融合同时给出
   两种策略，阈值都只在开发集 OOF 预测上冻结：
   - **统计学显著性加权融合**（`gated_power_law`，τ=0.1，γ=2）：按开发集
     配对 bootstrap 的 AUROC 差及 95% CI 决定两线权重与硬门控；各 run 的
     `summary/fusion_metrics.csv` 与 benchmark 的 `fusion_all.csv` 给出该结果。
   - **等权融合**（`equal`，固定 0.5:0.5）：两线概率直接等权平均；benchmark
     从各 run 保存的逐折预测按相同协议重新计算（不重新训练），阈值同样固定在
     开发集 OOF 等权融合预测上，结果写入 `fusion_equal_all.csv`。
5. **四种 XGBoost 基线**：Raw、常规 ICA、常规 MWF 与 xDAWN；与 ECMAD 使用相同导联、
   相同窗/试次、相同划分、相同 XGBoost 参数和受试者等权样本权重。
   xDAWN 按 ECMAD 的 channel group 分别拟合（每组每类 1 个成分，reg 1e-6），
   只在训练折拟合（ds004584 用全部训练窗并对被试等权；TUEP/TUAB 每条训练记录
   随机抽取最多 5 个窗；Flankers 用全部训练试次），验证/测试折只做变换；
   在成分信号上提取与 ECMAD 相同的 power/connectivity 两条特征线。
6. **划分**：受试者/患者级分层 20% 锁定测试集 + 开发集 5 折 CV
   （4/5 训练、1/5 验证）；测试集在所有折中保持锁定。
7. **比较**：ECMAD vs 每个基线，测试集配对 bootstrap（按受试者/患者重采样）
   的 ΔAUROC、95% CI 和 Holm p；融合概率单独做配对比较。

实现集中在 `eeg_bg/classifier_protocol.py`、`eeg_bg/classifier_analysis.py`
和 `eeg_bg/decomposition/multi_phase.py`。

## 运行

```bash
# ds004584（默认 MDD 18 导布局）
conda run -n eeg_pipeline python scripts/run_ds004584_ecmad_classifier.py \
    --stage all --workers 48 --train-threads 8 --layout std18

# ERP-CORE Flankers
conda run -n eeg_pipeline python scripts/run_erpcore_flanker_ecmad_classifier.py \
    --stage all --workers 16 --threads 8

# TUEP
conda run -n eeg_pipeline python scripts/run_tuep_ecmad_classifier.py \
    --stage all --workers 40 --train-threads 8

# TUAB
conda run -n eeg_pipeline python scripts/run_tuab_ecmad_classifier.py \
    --stage all --workers 56 --train-threads 8

# 跨数据集分析文档
conda run -n eeg_pipeline python scripts/build_ecmad_classifier_comparison.py
```

本地数据根：`~/Data/tuep/v3.1.0`、`~/Data/tuab/v3.0.1`、
`~/Data/ds004584`、`~/Data/ERP_CORE`（本地 ERP-CORE 缺 `sub-001`）。

## 结果

各 run 的 `summary/metrics_by_line.csv` 是单线主表，
`summary/fusion_metrics.csv` 是两线融合主表，
`summary/paired_contrasts_by_line.csv` 与
`summary/analysis/fusion_contrasts.csv`（ERP-CORE Flankers 写在
`summary/fusion_paired_contrasts.csv`）是配对比较。
跨数据集汇总的 `fusion_all.csv` 为统计学显著性加权融合，
`fusion_equal_all.csv` 与 `fusion_equal_contrasts_all.csv` 为等权融合指标与
配对比较。逐 run 的 `report.md` 含候选搜索、逐折稳定性、校准与队列信息。

| 数据集 | 单位 | 测试规模 | power 线 ECMAD | connectivity 线 ECMAD | 显著性加权融合 ECMAD | 等权融合 ECMAD | xDAWN power | xDAWN connectivity | xDAWN 融合 |
|---|---|---|---|---|---|---|---|---|---|
| ds004584 | 被试级 | 29 人 | 0.847 | 0.811 | 0.853 | 0.884 | 0.789 | 0.668 | 0.816 |
| ERP-CORE Flankers | 试次级 | 2,251 试次（8 人） | 0.602 | 0.534 | 0.602 | 0.600 | 0.573 | 0.571 | 0.587 |
| TUEP | 患者级 | 36 人 | 0.734 | 0.598 | 0.598 | 0.777 | 0.762 | 0.808 | 0.808 |
| TUAB | 患者级 | 453 人 | 0.903 | 0.868 | 0.903 | 0.913 | 0.892 | 0.895 | 0.892 |

总体读法（详见跨数据集报告）：

- ds004584：connectivity 线 ECMAD 0.811 远高于 Raw 0.574、ICA 0.542、MWF 0.447、
  xDAWN 0.668；加入 xDAWN 后四个基线的 Holm 校正使 ECMAD−MWF 从 p=0.013
  变为 Holm p=0.052（不再显著），ECMAD−xDAWN 也不显著。power 线 ECMAD 0.847
  与 Raw/ICA 相当，xDAWN 0.789。等权融合 ECMAD 0.884 为所有方法最高，高于
  显著性加权融合 0.853；等权融合的 ECMAD−基线对比在 Holm 校正后仍均不显著
  （Holm p=0.804）。
- ERP-CORE Flankers：power/connectivity 线在 0.60/0.53 的试次级水平；
  ECMAD 显著高于 MWF（Holm p 0.044/0.028/0.012）与 xDAWN 的 power 线
  （0.044），但 connectivity 线 xDAWN 0.571 显著高于 ECMAD 0.534（Holm 0.030）。
  等权融合 ECMAD 0.600，与显著性加权融合 0.602 接近；等权融合下 ECMAD 显著高于
  MWF（Holm p<0.001），其余对比不显著。
- TUEP：测试集 36 人，全部 AUROC 对比在 Holm 校正后不显著；xDAWN 的
  connectivity 线（0.808）明显高于 ECMAD（0.598）与 Raw/ICA，但 Holm p=0.268。
  power 线 ECMAD 的平衡准确率比 Raw 高 0.23（Holm p=0.006），但 AUROC 无差异。
  等权融合 ECMAD 0.777 高于显著性加权融合 0.598（后者在开发集偏向仅用
  connectivity 线），但 xDAWN 等权融合 0.867 仍最高；等权融合对比 Holm p≥0.772。
- TUAB：power 线所有方法都在 0.886–0.903，ECMAD 0.903 最高但不显著；
  connectivity 线 xDAWN 0.895 最高，ECMAD 0.868 显著高于 ICA 0.837
  （Holm p=0.006）和 MWF 0.798（0.004）；加入 xDAWN 后 ECMAD−Raw
  （Holm p=0.058）与 ECMAD−xDAWN（Holm p=0.058）都在边缘、不再显著。
  等权融合 ECMAD 0.913 为所有方法最高；ECMAD 相对 ICA/MWF 的等权融合 raw p
  分别为 0.024/0.045，但 Holm 校正后（0.096/0.135）均不显著。


详细对比见 `results/ecmad_classifier_benchmark/report.md`。

## 局限

- 下游分类 AUROC 是任务相关信息的间接指标，不能单独证明生理去噪正确性。
- 各数据集测试集有限；"未显著"不等于"无差异"。
- ECMAD 在开发集搜索 14 个相位/分支候选，基线为单一模型；测试集未参与选择，
  但开发集 OOF 一列对被选候选偏乐观。
- ERP-CORE 是试次级 congruent/incongruent 解码，不能与疾病分类 AUROC 直接横比。
- xDAWN 是监督基线（空间滤波器用训练折标签拟合），与 ECMAD 的"无标签分解 +
  下游 XGBoost"不同；它衡量的是"有监督空间滤波能保留多少任务信息"，不是
  无监督去噪的对照。各数据集上 xDAWN 在 connectivity 线的表现差异很大
  （TUEP/TUAB 最强，ds004584 居中，Flankers 也高于 ECMAD），说明结论依赖
  数据集与特征线。
- 等权融合与统计学显著性加权融合可能给出不同排序：显著加权融合会根据开发集
  证据剔除弱线，等权融合则始终保留两条线，可能稀释强线（如 TUEP 的
  connectivity 线）或保留互补信息（如 ds004584）。benchmark 的等权融合指标由
  保存的逐折预测重新计算，未重新训练模型，阈值固定在开发集 OOF 等权融合预测上；
  ERP-CORE Flankers 的 ECMAD 等权融合同样使用每条线各自选中的 ECMAD 候选。
