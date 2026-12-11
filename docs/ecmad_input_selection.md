# ECMAD 输入选择与 XGBoost 二分类

## 一次调用获得最终模型指标

从项目根目录运行，提供带标签的输入和 YAML 配置。对于其他 EEG 二分类数据集，
使用项目提供的清单配置；CSV 格式见下文“接入其他二分类数据集”。

```bash
conda run --no-capture-output -n eeg_pipeline python -m eeg_bg.ecmad_classifier \
  --input /path/to/records.csv --config configs/manifest_input_selection.yaml
```

ds003478 可直接传 BIDS 数据目录。此配置随附固定的记录 ID、标签、历史划分和预期保留窗数，
用于核对队列和保留窗数。此入口默认使用自动脑区分组。

```bash
conda run --no-capture-output -n eeg_pipeline python -m eeg_bg.ecmad_classifier \
  --input "$HOME/Data/ds003478-1.1.0" --config configs/ds003478_classifier.yaml
```

Python 调用返回同样的字典：

```python
from eeg_bg.ecmad_classifier import run_experiment

result = run_experiment("/path/to/records.csv", "configs/manifest_input_selection.yaml")
print(result["selected"], result["metrics"]["auroc"])
```

程序依次执行开发集特征准备、三折选择、全开发集重训和留出集评估。
标准输出是一份 JSON，进度写入标准错误。结果中的 `selected` 给出功率和连接性各自
选中的输入；`metrics` 包含受试者级 AUROC 及 95% 区间、AP、准确率、平衡准确率、
精确率、召回率（灵敏度）、特异度、阳性类 F1、冻结阈值和混淆矩阵。
没有预测阳性时精确率取 0。每个输入清单必须包含标签和划分。
单个无标签受试者可用下文的 `predict` 入口获得概率。

标准输出与运行目录中的 `final_metrics.json` 内容一致。产物保存在
`<paths.results_dir>/runs/<运行指纹>/`，完整目录见运行日志。相同输入和配置再次
运行时复用特征并重新拟合、评估；不同指纹独立保存。YAML 的可选
`execution.workers` 控制特征提取进程数，默认 4。

## 由导联名称生成 ECMAD 分组

两个分类器配置均启用 `channels.channel_groups: auto`。给定有序导联列表即可生成 ECMAD
组，模型会将分组结果写入运行清单和模型包的 `config.channels.regional_groups`。
自动模式固定分为四个区：前额、左颞中央、右颞中央、枕顶。例如，以下布局产生
前额 `[Fp1, Fp2, F7, F8]`、左颞中央 `[T7, P7, C3, Cz, P3]`、
右颞中央 `[T8, P8, C4, P4]`、枕顶 `[P3, Pz, P4, O1, O2]`。

```yaml
channels:
  standard_19: [Fp1, Fp2, F7, F8, T7, T8, P7, P8, C3, Cz, C4, P3, Pz, P4, O1, O2]
  channel_groups: auto
```

每个区的候选电极池都是超集，覆盖 10-20、10-10 与 10-5 的全部电极，再与该数据集的
实际布局求交得到该数据集的分组。前额含 FP、AF 和 F 行（含 Fz）；左/右颞中央含同侧
F 行内侧（F1–F6）、FC、FT、T、C、TP、CP 与 P 行电极，左区另含中线 Cz 与 FCz；
枕顶含 CP、P 行内侧、PO 与 O 行（含 Pz 与 CPz）。F3/F4 同时参加前额与同侧区，
P3/P4 同时参加同侧区与枕顶，沿用 ECMAD 的相干性加权融合。19 导联布局的自动分组与
TUAB/TUEP 脚本中固定的四组完全一致（组内按布局顺序排列）。
兼容 T3/T4/T5/T6 与 T7/T8/P7/P8 的新旧命名、大小写，以及常见 EEG 前缀和
-REF/-AR/-LE 后缀。新旧命名依据 [IFCN 电极命名规范](https://doi.org/10.1016/j.clinph.2017.06.254)。

布局只应列出参与分析的单极 EEG 电极。只剩一根导联的区域无法估计通道间成分；
单个记录缺导联时按组内实际可用导联计算，至少需要两根。没有进入任何有效组的导联
在分解阶段保留于 specific，coherent 为零。显式传入二维导联列表可使用自定义分组。
连接性特征的同源电极对仍由 `selection.pairs` 指定。复现此前四个固定组的
ds003478 分类实验可使用 `configs/ds003478_input_selection.yaml`。

## 分阶段运行原实验

在项目根目录使用 `eeg_pipeline` 环境。首次 ds003478 实验读取
`~/Data/ds003478-1.1.0`，并对照历史记录清单逐记录核对保留窗数。
运行结果写入 `results/ds003478_input_selection/`。

```bash
conda run --no-capture-output -n eeg_pipeline python scripts/run_ecmad_input_selection.py all --workers 4
```

阶段依次为 `prepare`（只缓存开发集特征）、`select`（共用受试者三折）、
`fit`（全开发集重训两位优胜者与 Raw 对照）、`evaluate`（处理 holdout 和统计）。
单独调用任一阶段时使用相同配置与输出目录。记录级特征写入采用原子替换。
运行清单记录源文件标识、依赖版本、有效配置及实现指纹。配置或指纹变化时使用新目录。
`all --smoke` 仅使用原开发集的十名受试者，八人用于交叉验证、两人用于模拟测试，
输出目录自动增加 `_smoke` 后缀。正式 holdout 保留至模型冻结后。

可选地在 `selection` 中加入 `fusion` 块以启用非等权融合：

```yaml
selection:
  fusion: {strategy: power_law, tau: 0.1, gamma: 2.0}
```

`strategy` 支持 `equal`、`hard`、`power_law`。缺少该块时保持原有 0.5:0.5
等权行为，历史 ds003478 结果可复现。融合权重写入 `selection.json` 与
`model.joblib`，预测和评估都使用同一冻结权重。

## 对一个新受试者预测

向 `--input` 传入同一受试者的一条或多条原始 EEG 记录（SET、EDF 或 FIF）。
传入 SET 时将配套 FDT 放在原位置。预测入口从模型包恢复通道顺序、参考、滤波、
分解参数、特征和阈值，输出两个单支概率、等权概率和二元判定。

```bash
conda run -n eeg_pipeline python scripts/run_ecmad_input_selection.py predict \
  --bundle results/ds003478_input_selection/model.joblib \
  --input ~/Data/ds003478-1.1.0/sub-001/eeg/sub-001_task-Rest_run-01_eeg.set
```

## 接入其他二分类数据集

复制 `configs/manifest_input_selection.yaml`，更新阳性定义、通道别名、
`channels.standard_19`（有序布局，支持其他通道数）和连接性特征使用的同源电极对。在一次调用入口传入
`--input records.csv --config <配置文件>`。
CSV 列为 `participant_id,recording_id,path,label,split`，标签取 0/1，
split 取 development/holdout。相对文件路径相对于 CSV 解析。每条记录 ID 唯一，
每人只有一种角色和标签。可提供 `expected_windows` 校验保留窗数。
协议使用所选可用通道的平均参考、固定长度非重叠窗、Raw 伪迹掩码与连续保留区间内的
50% 重叠相加；要求分析带宽覆盖 0.5–40 Hz。连接性缺失值由 XGBoost 原生处理。

## 审核结果

- `splits.csv`、`recordings.csv`、`{development,holdout}_windows.csv` 对照人、记录和窗起点。
- `leaderboard.csv` 给出每个候选的三折 AUROC、特征维数和缺失比例。
  `development_oof.csv` 保存全部候选的一人一条折外概率。
- `selection.json` 记录两条优胜管线、各族前两名差距、两种集成的冻结阈值。
  `model.joblib` 包含可重载模型，`timings.json` 给出各阶段墙钟秒数。
- `holdout_predictions.csv`、`holdout_metrics.json`、`report.md` 包含逐例结果、
  两个单支与集成 AUROC、Raw 对照、配对差值及区间。ds003478 阳性表示 BDI ≥20。
