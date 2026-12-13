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
单个无标签受试者可用下文的 `predict_records` 获得概率。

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
连接性特征的同源电极对仍由 `selection.pairs` 指定。沿用此前 ds003478 的四个固定组
可使用 `configs/ds003478_input_selection.yaml`，此配置也已启用自适应融合。

## 自适应概率融合

通用清单和 ds003478 配置继承以下默认值。

```yaml
selection:
  fusion: {strategy: gated_power_law, tau: 0.1, gamma: 2.0}
  bootstrap_samples: 2000
```

每条管线按三折验证 AUROC 均值选择输入。随后合并各折的开发集折外预测，
每人一对概率。记 Δ 为功率 AUROC 减去连接性 AUROC，d = |Δ|。
按类别分层、按受试者配对重采样 2,000 次（种子 42），计算 Δ 的 95% 百分位区间。

- 两者持平时各占 0.5。
- d ≥ τ，或区间严格排除零且方向与 Δ 一致时，仅保留较高 AUROC 的管线。
- 其余情况下，较弱管线权重为 `0.5 × (1 − (d / τ)^γ)`，较强管线取余量。
  γ 必须大于 1。默认 γ = 2 时，d 为 0.025、0.05、0.075 时弱管线依次占
  0.46875、0.375、0.21875。

最终概率为两条管线概率的加权和。自动选择模型与 Raw 对照各自用开发集预测确定
权重和最大化平衡准确率的阈值。留出评估和无标签推理复用冻结值。
`selection.json`、`model.joblib` 和 `final_metrics.json` 的 `fusion` 与
`raw_fusion` 记录权重、开发集 AUROC、差值区间及触发条件。
区间基于已选候选的固定折外预测，未计入候选筛选和重训的不确定性。
显著性仅用于定权，评估增益需要另与等权或单支预测配对比较。

仍可选 `equal`、`hard` 或仅使用差值的 `power_law`。旧配置未指定融合策略时保持等权。
本次修正了 `power_law` 曲线，旧公式 `0.5 × (1 − d / τ)^γ` 在 γ > 1 时下降逐渐减慢。
旧模型包沿用保存的权重。新实验会使用新的运行指纹。

## 对一个新受试者预测

同一人的一条或多条原始 EEG 记录可直接传给 `predict_records`。
模型包恢复通道顺序、预处理、分解、特征、两条管线的权重与分类阈值。
输出包含两条单支概率、融合概率和二元判定。

```python
import joblib
from eeg_bg.input_selection.model import predict_records

bundle = joblib.load("/path/to/run/model.joblib")
print(predict_records(bundle, ["/path/to/recording.edf"]))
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
