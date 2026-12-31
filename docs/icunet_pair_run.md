# 3090 上复现 IC-U-Net 与 ECMAD 配对实验

对应 [主设计](icunet_pair_protocol.md)、[冻结检验](icunet_pair_inference.md) 和 [补充对照](icunet_pair_controls.md)。所有路径以单独的实验根目录为基准。此次服务器根目录为 `/home/sujunhang/ecmad_runs/icunet_pair_cpu_20261227/paired`。数值核心取自本仓库 `d142d807eb54fc7adc9c9c3fe6c23b41d31fcefa`。新脚本和 23 项测试与该版本隔离存放，完整运行不要求修改服务器的原仓库。

## 输入和复核

- 实验主机只读取现有数据。默认目录为 `~/Data/TDbrain_EC/{Control_EC/raw,MDD_EC/Raw}`、`~/Data/MDD_EO_processed/{HEALTHY/raw,MDD/raw}` 以及 `~/Data/TDbrain_EC/TDBRAIN_participants_V3.1.xlsx`。可通过 `EEG_DATA_ROOT` 改根目录。按电极名称规范化前先检查重复映射，按受试者与访次连接两种眼状态。
- 主机 `inputs/expected.csv` 含 1,064 个原始 EDF 的 SHA-256 和历史分组信息。使用 `inputs/splits.csv` 复核每个病例在十折里的角色。生成清单时只读历史汇总中的标签、ID、访次数和折号。脚本为当前版本的特定人群固定输入哈希，不能把其他数据静默当成本次复现。
- 使用 [作者的冻结版本](https://github.com/roseDwayane/AIEEG/tree/7f4f27dbf79c0909a0993f680209cf24c32f7791)。原始文件分别来自 [网络定义](https://github.com/roseDwayane/AIEEG/blob/7f4f27dbf79c0909a0993f680209cf24c32f7791/model/cumbersome_model2.py) 和 [第 60 轮 checkpoint](https://github.com/roseDwayane/AIEEG/blob/7f4f27dbf79c0909a0993f680209cf24c32f7791/model/ICUNet/modelsave/checkpoint.pth.tar)，对应 `weights/cumbersome_model2.py` 和 `weights/checkpoint.pth.tar`。校验摘要见 [protocol.py](../scripts/icunet_pair/protocol.py)。模型按 CPU 受限反序列化并严格加载参数。服务器此次目录已具备这些文件，后续复核不需再下载。
- 复核一切源布局、分组、整组执行情况和每 4 秒非平坦计数。本实验只在 IC-U-Net 的网络入口填入八个缺位置。先检查真实的 22 导，再扩展并投影回原布局。任何未经解释的平坦或缺损均使流程中断。原版逐相位分解与加速版在 8 条记录上比较，实际修正的频点另有记录。

## 启动与恢复

在本地仓库、已挂载本地 MDD 数据且需要重建清单时运行下列命令。此次清单已经核实。

```bash
umask 077
conda run --no-capture-output -n eeg_pipeline python -B -m scripts.icunet_pair.inputs \
  --root results/icunet_pair_cpu_20261227
```

复现全流程用新的私有目录，沿用已校验的权重和清单。以下命令在 3090 上执行。已有正式目录应只读查阅，复现实验输出至新目录。

```bash
set -euo pipefail
umask 077
export PATH="$HOME/miniconda3/bin:$PATH"
original="$HOME/ecmad_runs/icunet_pair_cpu_20261227/paired"
run="$(mktemp -d "$HOME/ecmad_runs/icunet_replay_XXXXXXXX")"
ln -s "$original/inputs" "$run/inputs"
ln -s "$original/weights" "$run/weights"
export PAIR_WORKERS=8
bash "$original/recheck/src/scripts/run_icunet_mdd_pair.sh" "$run" all > "$run/run.log" 2>&1
```

脚本对原生线程和每模型 CPU 线程均设上限 1，隐藏所有 CUDA，nice 值为 12。默认单阶段按顺序运行，原运行中互不依赖的增量实验与主实验并行。可以分阶段执行。以下阶段都由同一入口接受。

| 阶段 | 主要产物与继续条件 |
|---|---|
| check | 合成测试、源清单、导出量程及波形重复分析，无跨受试者重复 |
| prepare | 原版试跑、数值修正个例、全量分解、实际贡献窗口诊断、重建误差，完成后核实 1,060 条 |
| features | 每条波形缓存先重读哈希和三项通道检查，得到 1,060 × 13 × 333 特征及直接生理量 |
| train | 开发折、一次性留出模型、首访重训、元数据探查、无数值重试人群、跨状态解释 |
| null | 同人在全部访次上同步随机交换标签，199 套重训练和留出解释 |
| controls | 98 人 × 4 种信号 × 2 极性的探针，原波形未改写，21 个主模型重载复验 |
| boundary | [记录边界的事后检验](icunet_pair_boundary.md)，中段与限幅配对重训、峰值对照、同步实测 Oz，前中末三个等长时段比较 |
| summarize | 读取拟合和核验凭据，整人重采样，输出主汇总表与独立复核。时段表在 boundary 阶段生成 |

监控时查看 `tail -n 20 "$run/run.log"`、`df -h "$run"`、`free -h`、`uptime`。正式任务分阶段运行，日志和退出码单独在 `log/` 下。模型标记为 `outputs/models/{dev,test,null}.json` 和各单元 `complete.json`。已完成的前置步骤可按阶段复核，未完成阶段使用同一目录、同一代码和同一输入重启。各模型先验证依赖和结果哈希，完整单元才会复用。波形重新加载也逐条复核。检测到源数据、脚本、分组、签名、数值或通道问题时，保留失败日志并更换新输出目录，修复后从受影响步骤的最早依赖重新执行。不要删除旧结果或绕过签名。主实验留出评估若因新假设更改方案应标记为探索性。

## 结果索引

- `outputs/audit/{source,pairs,export}.csv` 仅在服务器保存原始记录标识，`waves_coverage.npz` 和 `waves_ridge.csv` 定位精确相位、窗口和频点。通道状态码 0、1、2 分别为非平坦、恒零、非零常量。
- `outputs/quality/` 的 `coverage.csv`、`groups.csv`、`numeric.csv` 含全部、开发、每折、留出和两种眼状态的分母与导联数。计算每导非平坦覆盖率时，用该列计数除以 `windows`。计算所有导窗覆盖率时用 `nonflat/expected`。直通、未采集、门控关闭与数值错误分别处理。
- `outputs/models/fold00/state/ic/full/` 中的 `model.ubj`、`learner.json`、`held.npz` 分别保存最终 IC 联合状态模型、训练参数和留出预测、SHAP、训练标化与背景索引。fold01–10 为开发折。单支与联合模型都独立训练，模型头使用默认树参数。删列实验保存预测和收据。
- `outputs/summary/` 主统计，`outputs/readout/` 同模型跨状态归因和解释基准对照，`outputs/probe_summary/` 已知增量，`outputs/strict/` 无重试数据重训。病例级特征、预测和原始波形不写入公开汇总。所有统计均为固定模型的条件推断。
- `outputs/alignment/` 匹配实测 Oz 的秩相关与配对差，`outputs/boundary_summary/` 中段、限幅和峰值对照，`outputs/temporal_alignment/` 对应时段的 Oz 相关性，`outputs/position_summary/` 等时长位置对照。首段和末段共增加 462 项拟合，中段复用并复核。用 3,350 + 946 + 462 核对 4,758 个拟合单元，计入置换、首访、元数据、无重试及诊断敏感性实验。
- `outputs/verification/` 的 checks.csv 独立重算 660 个全模型，完整性标记见 verification.json。复核聚合表可在报告目录运行 `conda run -n eeg_pipeline python -B validate.py`。表格和离线 HTML 可依次运行同目录中的 tables.py、render_review.py。需要重绘图时，在具有中文字体的源码目录执行 `conda run -n eeg_pipeline python -B -m scripts.icunet_pair.figures /path/to/report_directory`。

补充检查只复用经过签名核对的真实输入。每个模型只允许 CPU 单线程，核对默认二元逻辑目标、100 轮和 SHAP 最大可加性误差小于 0.0001。留出 98 人，折外 391 人，限幅中段是 71 与 293 人。缺失或全零的枕部归因按零值处理该归因量，相关系数无定义时保留缺失。训练标签交换须有 199 × 7 个独立完整标记，验证目录中不得含新的受试者级导出。

已报告结果按原始逐阶段执行产生，修正版单入口用于复现到新目录。保持不同源码和特征缓存的签名隔离。原运行汇总含第二次提取的完整比对收据，修正版从一开始生成正确的序列，并在 `periods --replay` 独立重算两套预测特征。两种收据的字段及摘要不同，核验目标是预测输入和结果。

## 4 秒序列的修正记录

首版在 NumPy 中混用了电极列表和分散的整数索引，逐段时间序列 `occ` 输出形状为 1,060 × 2 × 30。它错误地在分支轴上取平均。120 秒的绝对功率表、分类输入 `X` 和等分对照 `half` 通过其他代码生成。比较阶段的断言阻止了这一字段进入统计。冻结版本完整保存在服务器原目录的 `src`，不得把这份旧 `occ` 当成分析输入。实际统计读取 `outputs/physiology/periods.npz`，从波形用 SciPy Welch 独立计算 1,060 × 13 × 30 序列并核对所有频带均值，另用 CSD 积分得到交叉项。

本地源代码和服务器 `recheck/src` 已使用末两导切片并检查形状。独立复算从波形重提全量特征，各键实行字节比对，只有上述时间序列允许改变，且必须与独立 Welch 一致。凭据为 `outputs/physiology/{periods,replay}.json`。新任务用修正版代码和新目录，原版本仅用于核对旧归档。全流程的独立汇总验证位于 `outputs/verification/`，用另一种受试者分组方式、scikit-learn 评分和按列名选择的 SHAP 重新计算主结果。
