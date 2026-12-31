# MDD_EC 与 MDD_EO 末端异常核查及复现

本轮编号使用 2026-12-27 UTC。阅读入口为 [汇总报告](../results/mdd_tail_origin_20261227/report.md) 和 [可缩放离线网页](../results/mdd_tail_origin_20261227/report.html)。实验代码在 [scripts/mdd_tail](../scripts/mdd_tail)，另需同一工作区的 [配对实验源码](../scripts/icunet_pair) 和原模型，底层仓库版本 `d142d807eb54fc7adc9c9c3fe6c23b41d31fcefa`。这些新增文件没有包含在该 Git 提交中。下述数值是这批输入的复核结果，不是适用于其他数据集的验收阈值。

## 先读结果

**不能把旧全长诊断分数、分支 SHAP 排名或相干占比组差直接解释为疾病生理信息。** 目录名 Raw 对应的文件是 250 Hz、EDF+C、已处理的 TDBRAIN 子集。1064 份源 EDF 中，实验截点前 4 秒有 1052 份超过 200 µV，真正文件末 4 秒有 1061 份超过 1 mV。1056 份符合多路共同归零后双向滤波的形状。EC 另外 6 路保留直流的辅助信号在 534 / 534 份上独立确认了相同时刻。未取得目标对象的 500 Hz BDF、转换前文件及转换脚本，因此只能确定最可能的运算顺序。不能在采集结束、原文件补齐或转换程序读入后的上游处理之间唯一归责。

- 同长度保留 [0,108) 和 [12,120)，旧 12 秒分块的 0.1 rad S+C 在原留出划分中，去尾减去头的 AUROC 分别为 EC −0.117、EO −0.137。仅考察每项的区间均不含零。在同一 98 人上对 26 项共同校正，8 项区间全为负，0.1 rad 联合未通过。裁后 24 项对比无一能稳健显示优于 Raw。
- 同样的比较，α 相干功率占比组差由 −18.58 / −24.11 变为 +0.88 / +0.98 个百分点。排除异常和重复并跨两种状态联合计算区间后，组差变化仍然很大。部分 EO δ 的剩余差异对人群选择敏感。
- 仅改结束时刻，先固定这次按旧 12 秒分块重训的模型和各人背景。模拟归零由 120.578 秒提前到 120.016 秒，0.1 rad S+C 的留出输出在 EC 99 人、EO 98 人中全部上升，平均 +0.927、+0.900。α 相干占比在同人内上升 20.16 和 27.06 个百分点。不得把有意按标签指定模拟时刻的压力测试当作性能。
- 即使只看前 96 秒，使用旧 0.02 rad C 分量 EDF 的 EC 五折默认 XGBoost 比浮点重建高 0.185 AUROC。同一波形仅将步长从 0.015 改为 0.120 µV，冻结模型的 MDD 输出在 98 人中全部升高。避开最后几个窗不能去掉分量写盘时带来的整段精度差。
- 同一受试者开闭眼的后部 α 反应仍然存在。20 秒配对流程去尾 8 秒重训，Raw、ECMAD、IC-U-Net 的眼状态 AUROC 依次为 0.978、0.978、0.979。两种方法的归因对比随重训变化，不能据此确定哪一支只含神经活动。
- EC 原五折的 15,314 个窗固定后，默认参数重训 0.02 rad C。原响应、旧量程为 0.869，只扣结束响应为 0.860，只换浮点表示为 0.713，两项都改为 0.715。与之相对，前 96 秒每记录一行特征的十折模型，24 项全长量程相对浮点的留出差均不超过 0.022，逐项区间都含零。精度效应依赖下游用法。

## 记录检索

逐人文件保留在本机结果的 `private/` 下。不要把这个目录加入 Git、打进汇总包或搬到另一台主机。用系统浏览器离线打开 `private/index.html`，按受试者、访次和眼状态切换。可在搜索框输入 `#405` 直接定位事件表第 405 行，或打开 `private/index.html#405`。第 1 行是表头，检索条目与事件表排序不同，逐条用访次和峰值交叉校验。逐点明细使用从零开始的样本号和相对文件起点的秒数。没有可核对的真实墙钟。250 Hz 下一个采样点是 4 ms，2 ms 的候选时刻来自模型估计。

| 文件 | 含义 |
| --- | --- |
| `private/events.csv` | 1064 行。`cut_*` 为 [116,120)，`eof_*` 为 [T−4,T)，T 是物理文件总秒数。列出第一次超限、峰值采样点、带符号幅度、导联和同步超限数。空首发时间表示没有超限。 |
| `private/channels.csv` | 30,868 行，按 `id,channel` 查。`model` 区分 22 个建模导和其他导联。`cut_uv`、`eof_uv` 是绝对峰所在点的带符号电位。 |
| `private/excursions.csv` | 57,227 个 [112,T) 内逐导超限区间。`first_sample` 含起点，`stop_exclusive` 不含终点。严格大于 200 µV。 |
| `private/recordings.csv` | 斜率峰在右侧样本 `jump_sample_right`，`step_s` 为拟合归零时间，`strong` 表示是否达到三项匹配标准。弱匹配不据拟合时刻作生理推断。 |
| `private/residual_peaks.csv` | 扣除拟合响应前后的超限与峰值。单独核对弱匹配和早段已有毫伏级异常者。 |
| `private/flat_classified.csv`、`private/unstable.csv` | 旧分支恒定原因与数值异常的记录、相位、导联、窗和求解诊断。 |

页面从第 112 秒开始显示逐点波形。筛选“前 100 秒超 1 mV”显示这段的峰值、导联和秒数，筛选“末窗残差超 200 µV”仅纳入模板匹配可靠的文件。用“全导末窗残差峰”直接跳到相应采样点。只需更新前端资产与事件索引时可用 `local_tail_stage viewer --assets-only`，保留原信号缓存。

## 输入与权限边界

本机使用仓库根目录和 `eeg_pipeline`。服务器用同名环境，CPU 训练及网络推理。先用 `conda info --base` 及 `conda env list` 核实环境。需要原始数据授权、原实验结果、十折划分、IC-U-Net 的权重和对应的核验清单，详见 [配对运行说明](icunet_pair_run.md)。没有在新的实验里下载其他人的 EEG。两机使用各自已有的文件，清单哈希和时间定位分别核对。

| 数据 | 本机相对 `~/Data` | 3090 相对 `~/Data` |
| --- | --- | --- |
| EC 对照与 MDD | `MDD_EC/Control/raw`、`MDD_EC/MDD/Raw` | `TDbrain_EC/Control_EC/raw`、`TDbrain_EC/MDD_EC/Raw` |
| EO 对照与 MDD | `MDD_EO_processed/HEALTHY/raw`、`MDD_EO_processed/MDD/raw` | 同本机 |
| BDF 技术对照 | `Non-MDD_EC/raw` | `TDbrain_EC/Non-MDD_EC/raw` |

还需要源信号旁的成分 EDF 与分解元数据。本机需要 `~/Downloads/TDBRAIN_participants_V3.1.xlsx`，可用 `--workbook` 显式指定。结果目录应作为下列旧结果的同级目录，以便解析 `args.out.parent`。

- `mdd_ec_cv`、`mdd_eo_cv`、`mdd_coherent_share_delta`、`mdd_eo_stacked_fusion`。
- `tdbrain_ec_ecmad_classifier`、`tdbrain_clustering`、`mdd_to_ds003478_transfer`。
- `icunet_pair_cpu_20261227` 的冻结输入。时间归因核对还要有历史 Git 对象 `e0b2bf1`。

本轮 3090 运行根目录为 `~/ecmad_runs/mdd_tail_origin_20261227`，旧配对根目录为 `~/ecmad_runs/icunet_pair_cpu_20261227/paired`。后者含 `inputs/`、`weights/`、`outputs/` 及 `recheck/outputs/`。使用独立代码快照，不修改正在执行或以往实验的导入文件。本机的 `mask_plan.json` 不需要传给服务器。服务器原位重建数据行、掩码和分折，比较共同字段的规范 JSON 摘要。初次复核中旧 QC 辅助函数曾重写旧配对根目录的 `recheck/outputs/quality/`。核对三个 CSV 与原主 QC 一致，JSON 仅对应重检特征包的校验值不同。当前 `paired.references` 只读取已保存的核验结果。

## 本机取证

在仓库根运行。例子使用新目录，保留本轮结果。以下命令采用 Bash。只读现有输出时，无需执行任何训练或源文件重放。

```bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OUT=results/mdd_tail_replay
export PRIOR=results/icunet_pair_cpu_20261227
mkdir -p "$OUT/log"
local_tail_stage() {
    local stage="$1"
    shift
    conda run --no-capture-output -n eeg_pipeline python -uB -m "scripts.mdd_tail.$stage" \
        --data "$HOME/Data" --prior "$PRIOR" --out "$OUT" --workers 3 "$@"
}
conda run --no-capture-output -n eeg_pipeline python -B -m pytest -q \
    tests/test_scripts/test_mdd_tail.py tests/test_scripts/test_icunet_pair.py \
    tests/test_scripts/test_icunet_pair_summary.py tests/test_scripts/test_28_mdd_coherent_share_delta.py
local_tail_stage inventory
local_tail_stage locate
local_tail_stage archive --history results
for stage in legacyproof bridge calibration fractional cessation auxiliary ordering samplegrid \
             intervals spatial residuals evidence workbook historical
do
    local_tail_stage "$stage" 2>&1 | tee "$OUT/log/$stage.log"
done
local_tail_stage conditional --study saved
for stage in support temporal_archive sister scope technical_groups mask_plan integrity viewer
do
    local_tail_stage "$stage" 2>&1 | tee "$OUT/log/$stage.log"
done
```

`bridge` 和 `fractional` 的写盘反事实只在临时位置新建对照，输入 EDF/BDF 按只读方式打开。`legacyproof` 逐频重算用时较长。`integrity` 从区间表反推逐点超限，不需要重新从文件解码或训练。

## 3090 单独复现

在新的私有目录中预置相同代码快照 `src/`。需要仓库 `eeg_bg/`、`scripts/icunet_pair/` 与本次服务器模块，Python 路径从该目录解析。源文件快照不要夹带本机输出、记录掩码、逐人数据或 `private/`。以下按依赖顺序串行，真正执行时不相关分支可以低优先级并行。`STAGE_WORKERS` 控制外层工作进程数，按主机情况降低。运行中检查 `uptime`、`free -h`、`df -h .` 和各阶段日志，避免与共享任务争用资源。

```bash
set -euo pipefail
umask 077
cd "$HOME/ecmad_runs/mdd_tail_replay"
export PRIOR="$HOME/ecmad_runs/icunet_pair_cpu_20261227/paired"
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export STAGE_WORKERS=4
mkdir -p log outputs
server_tail_stage() {
    local stage="$1"
    shift
    local tag="${stage}_$(date -u +%Y%m%dT%H%M%S)_$$"
    local code=0
    nice -n 12 conda run --no-capture-output -n eeg_pipeline python -uB \
        -m "scripts.mdd_tail.$stage" --out outputs --server --data "$HOME/Data" \
        --prior "$PRIOR" --workers "$STAGE_WORKERS" "$@" >"log/$tag.log" 2>&1 || code=$?
    printf '%s\n' "$code" >"log/$tag.exit"
    tail -n 5 "log/$tag.log"
    return "$code"
}
server_tail_stage inventory
server_tail_stage locate
server_tail_stage alignment
server_tail_stage technical

server_tail_stage paired --smoke
server_tail_stage paired
server_tail_stage paired_fit
server_tail_stage paired_stats
server_tail_stage conditional --study paired
server_tail_stage paired_difference
server_tail_stage clock_shift --smoke
server_tail_stage clock_shift
server_tail_stage clock_readout
server_tail_stage clock_verify

server_tail_stage legacy_features --smoke
server_tail_stage legacy_features
server_tail_stage legacy_fit
server_tail_stage legacy_stats
server_tail_stage conditional --study legacy
server_tail_stage crossstate
server_tail_stage dose --smoke
server_tail_stage dose
server_tail_stage dose_stats

server_tail_stage lattice --smoke
server_tail_stage lattice
server_tail_stage lattice_fit
server_tail_stage lattice_stats
server_tail_stage conditional --study lattice

server_tail_stage masked --prepare
server_tail_stage masked --smoke
server_tail_stage masked
server_tail_stage masked_fit
server_tail_stage masked_stats
server_tail_stage rounding_readout

server_tail_stage factorial --smoke
server_tail_stage factorial
server_tail_stage factorial_fit
server_tail_stage factorial_stats
```

每个 `--smoke` 只检查少量记录的路径与数值。要验收全量，需进一步核对下列条件。

- 代码阶段分别检查名称和布局、目标与全部参考、波形非平坦率。运行前还要在本轮真实输入上重做，不能只看单元测试。原始 22 导全部实测，7/5/5/5 四组完整。EC 和 EO 分别为 534 与 530 份，530 对访次，来自 489 名配对受试者。主分支不允许缺导补齐。IC-U-Net 网络另有 8 个插值位置，结果只回取原来的 22 导。
- 生成后逐阶段执行输入核验。每窗先检查有限值，再做时间轴峰峰值和恒定分类。检查组解析、重叠贡献者、相位抑制、再采样及数值加载。物理波形、文件量化、归一化和特征变换有不同的单位与作用。未解释平坦、求解失败、顺序错位、跨人分折、留出参与训练、哈希漂移或特征包缺失时，停止对应分支。
- CPU 模型检查设备、轮数、模型文件、样本顺序、正类概率和 SHAP 可加性。`legacy_fit` 1040 个模型，`paired_fit` 新拟合 1617 个，`lattice_fit` 740 个，`masked_fit` 50 个，`factorial_fit` 40 个，`technical` 另有 528 个技术变量模型。冻结推理、重叠样本的多次读出和十折集成不作为新模型数。原留出为 EC 99、EO 98，配对留出 98。不得把 1064 份文件当作 1064 个独立样本。
- `factorial` 依赖 `masked` 和 `lattice` 的完整凭据，先逐行比对 529 条 EC 入选记录与 15,314 个原窗，核验两个时域条件的求解历史。选择既有 0.02 rad C，只改变是否扣除估计的结束响应、是否使用原分量的保存精度。按原码距和零点舍入，不夹断码域外的值。历史第 10 块有一处 Fp1 数值抑制，重解后单列受影响的码值数。这组模型是受控复算，历史真实预测另见 `scope/masked.csv`。每个模型输出按原窗口、访次和人分层聚合，列出按时间区间对同人差的贡献，分母始终保留全部原窗。
- 每个汇总目录的 `receipt.json` 对应 CSV 的 SHA-256。进程终止只有退出码 0、全套输入输出校验和统计复算都通过才算完成。技术性错误后保留原始日志，先改失败阶段。只在源输入、代码签名、特征契约一致时命中缓存，重新按原命令跑受影响的阶段。签名变化需用新目录，不能取消保护。不要依赖日志中旧的进度行判断成功。
- 此次曾在早段量化对照发现 EO 的 0.02 rad C、T8、[28,32) 有两个相邻码严格交替，降为 125 Hz 后变成常量。核对原生码支持、滤波边界和最终波形后，按新签名完整重算。五折汇总曾因总体与匹配子集人数列重名中止，已分别计数并重跑统计，复用逐模型校验通过的 50 个模型。

## 本机汇总、校验和交付

只将 3090 端完成的汇总目录复制到本机同名结果目录。分别为 `crosscheck/remote.json`、`technical`、`paired_summary`、`periods`、`injections`、`verified`、`arch_summary`、`additional`、`dose`、`independent`、`controls`、`robustness`、`crossed` 和 `stratified/{paired,legacy,lattice}`。保留本机 `stratified/saved`。服务器的 `private`、特征包、模型目录及逐人预测无需同步。

回到前面的本机 Shell。`notes/` 是经人工核对的中文说明，来自本次结果或汇总包。重新计算后，先复核其中数字、图注和相应的 `web/brief*.html` 模板，再渲染。`render` 只组合文字和图，不会替作者判读新数据。PDF 需要本机 Node、Playwright 及可用的 Chrome，使用 `ECMAD_CHROME` 指定浏览器路径。脚本阻断网络请求，打印到 `output/pdf/`。首次调版可附加 `--preview` 输出到临时目录。

```bash
local_tail_stage alignment
local_tail_stage origin_plots
local_tail_stage sensitivity_plots
conda run --no-capture-output -n eeg_pipeline python -B -m scripts.mdd_tail.render --out "$OUT"
node scripts/mdd_tail/web/print_brief.cjs "$OUT"
conda run --no-capture-output -n eeg_pipeline python -B -m scripts.mdd_tail.verify_delivery --out "$OUT"
conda run --no-capture-output -n eeg_pipeline python -B -m scripts.mdd_tail.verify_delivery \
    --archive "$OUT/MDD_EC_EO_ECMAD_audit.zip"
```

## 如何设计下一次分析

保留完整源数据和当前溯源链。用从未参与模型选择的新样本，预先固定时间支持、相位、参照规则、标签和主终点。旧 12 秒分块可用前 108 秒，同人 20 秒配对可用前 112 秒，保留等长前裁对照。现有滤波对末端的影响到这些时刻较小，但临床可比性仍不成立。以浮点保存分量，避免逐记录动态量化。优先检验同人开闭眼 α 反应与重建，再用残差干预、独立眼电或其他直接参照验证信息来源。重新收集或核对相同处理批次中的两类样本后，才适合谈 MDD 相关生理信息。

数据来源可参见 [TDBRAIN 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9198070/) 与 [V3 发布说明](https://brainclinics.com/resources/tdbrain-dataset/introduction)。关于 EDF 标定和双向滤波的运算，参见 [EDF 规范](https://www.edfplus.info/specs/edf.html) 与 [MNE 说明](https://mne.tools/stable/generated/mne.filter.filter_data.html)。
