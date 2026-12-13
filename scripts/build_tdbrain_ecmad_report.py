#!/usr/bin/env python3
"""Build the self-contained HTML report for the TDbrain ECMAD comparison."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tdbrain_ec_ecmad_classifier"
REPORT = OUT / "report"
DATA = json.loads((OUT / "analysis" / "report_data.json").read_text())
METHODS = DATA["methods"]
LABELS = DATA["method_labels"]
COLORS = {
    "raw": "var(--m-raw)",
    "ica": "var(--m-ica)",
    "mwf": "var(--m-mwf)",
    "xdawn": "var(--m-xdawn)",
    "ecmad": "var(--m-ecmad)",
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def f3(value, digits=3):
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def f2(value):
    return f3(value, 2)


def pfmt(value):
    if value is None:
        return "—"
    if value < 0.001:
        return "&lt;0.001"
    return f"{value:.3f}"


def ci(low, high, digits=3):
    if low is None or high is None:
        return "—"
    return f"[{low:.{digits}f}, {high:.{digits}f}]"


def pct(value, digits=1):
    if value is None:
        return "—"
    return f"{100 * value:.{digits}f}%"


def mean_sd(mean, sd, digits=3):
    if mean is None or sd is None:
        return "—"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def table(headers, rows, numeric=(), note=None, classes=""):
    head = "".join(f"<th>{header}</th>" for header in headers)
    body = []
    numeric = set(numeric)
    for row in rows:
        cells = []
        for index, cell in enumerate(row):
            klass = ' class="num"' if index in numeric else ""
            cells.append(f"<td{klass}>{cell}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    note_html = f'<p class="table-note">{note}</p>' if note else ""
    return (f'<div class="table-wrap {classes}"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>{note_html}')


def figure(chart_id, caption, note="", height=390, extra=""):
    return (f'<figure class="figure {extra}">'
            f'<div id="{chart_id}" class="chart" style="min-height:{height}px"></div>'
            f'<figcaption><strong>{caption}</strong>'
            f'{f" — {note}" if note else ""}</figcaption></figure>')


def callout(html, kind=""):
    return f'<div class="callout {kind}">{html}</div>'


def metric_card(value, label, sub=""):
    return (f'<div class="metric-card"><div class="metric-value">{value}</div>'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-sub">{sub}</div></div>')


def section(number, title, body, anchor):
    return (f'<section id="{anchor}"><div class="section-head">'
            f'<span class="section-number">{number}</span><h2>{title}</h2></div>'
            f'{body}</section>')


# ---------------------------------------------------------------------------
# Derived tables
# ---------------------------------------------------------------------------
metrics = {row["method"]: row for row in DATA["metrics"]}
ci_map = {(row["method"], row["metric"]): row for row in DATA["metric_ci"]}
delong = {row["method"]: row for row in DATA["delong"]}
mcnemar = {row["method"]: row for row in DATA["mcnemar"]}
wilcoxon = {row["method"]: row for row in DATA["wilcoxon"]}
bootstrap = {(row["metric"], row["method"]): row for row in DATA["bootstrap"]}
calibration = {row["method"]: row for row in DATA["calibration"]}
fold_auc = DATA["fold_auroc"]
fold_ba = DATA["fold_balanced_accuracy"]
qc = DATA["qc"]
demo = DATA["demographics"]
state = DATA["state"]
candidates = DATA["candidates"]
candidate_by_name = {row["candidate"]: row for row in candidates}
selected = state["selected_ecmad"]
selected_row = candidate_by_name[selected]
best_test = max(candidates, key=lambda row: row["test_ensemble_auroc"])
test_n = DATA["completed_test_subjects"]
test_pos = DATA["test_positives"]
test_neg = DATA["test_negatives"]


def cv(method, metric):
    return ci_map[(method, metric)]


def cv_text(method, metric, digits=3):
    row = ci_map[(method, metric)]
    return ci(row["ci_low"], row["ci_high"], digits)


def fold_stats(method, table):
    values = [table[str(fold)][method] for fold in range(1, 6)]
    mean = sum(values) / len(values)
    sd = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5
    return mean, sd, min(values), max(values)


# ---------------------------------------------------------------------------
# Content blocks
# ---------------------------------------------------------------------------
cover = f"""
<header class="masthead">
  <div class="kicker">TDBRAIN · MDD_EC · 5-FOLD CROSS-VALIDATION</div>
  <h1>ECMAD 与四种 XGBoost 基线<br>在 MDD 静息态 EEG 分类中的比较</h1>
  <p class="lede">在 {state['n_subjects']} 名受试者（314 MDD / 174 Control）上，比较 ECMAD
  自动输入选择与 Raw、常规 ICA、常规 MWF、同分组 xDAWN 四种基线；固定
  {test_n} 人锁定测试集，开发集做 5 折分层交叉验证。</p>
  <div class="meta-line">
    <span>2026-12-07</span><span>random_state = 42</span>
    <span>22 通道 · 1–45 Hz · 125 Hz</span><span>15,314 个 4 s 窗</span>
  </div>
  <div class="metric-grid">
    {metric_card(f3(metrics['ecmad']['auroc']), 'ECMAD AUROC', cv_text('ecmad', 'auroc'))}
    {metric_card(f3(metrics['ecmad']['balanced_accuracy']), '平衡准确率', cv_text('ecmad', 'balanced_accuracy'))}
    {metric_card(f3(metrics['ecmad']['sensitivity']), '灵敏度', cv_text('ecmad', 'sensitivity'))}
    {metric_card(f"+{f3(metrics['ecmad']['auroc'] - metrics['raw']['auroc'])}", 'ΔAUROC vs Raw',
                 f"95% CI {f3(bootstrap[('auroc', 'raw')]['ci_low'])}, "
                 f"{f3(bootstrap[('auroc', 'raw')]['ci_high'])}")}
  </div>
</header>
"""

abstract = callout(
    f"""<strong>摘要。</strong> ECMAD 在开发集 OOF 上自动选择 <strong>0.02 rad / coherent</strong>
    分支（OOF AUROC 0.924），锁定测试集 AUROC <strong>0.863</strong>
    {cv_text('ecmad', 'auroc')}，平衡准确率 <strong>0.848</strong>，灵敏度 0.952，
    特异度 0.743。相对 Raw、ICA、MWF 的 AUROC 点估计分别提高
    +0.058、+0.024、+0.076，但 DeLong 检验均未达到显著（Holm p ≥ 0.339）；
    监督式 xDAWN 的 AUROC 最高（0.895），ECMAD 与其平衡准确率并列，
    并具有更高灵敏度与更稳定的逐折表现。在冻结阈值下，ECMAD 的二分类准确率
    显著高于 ICA 与 MWF（McNemar Holm p = 0.024 / 0.002），但该检验针对
    准确率而非平衡准确率，需结合类别不平衡解读。""",
    "abstract",
)

# ---- Section 1 ------------------------------------------------------------
split_rows = []
for row in DATA["splits"]:
    split_rows.append([
        row["fold"],
        f"{row['train_n']} ({row['train_mdd']}/{row['train_control']})",
        f"{row['validation_n']} ({row['validation_mdd']}/{row['validation_control']})",
        f"{row['test_n']} ({row['test_mdd']}/{row['test_control']})",
    ])
split_table = table(
    ["折", "训练集 n (MDD/Control)", "验证集 n (MDD/Control)", "测试集 n (MDD/Control)"],
    split_rows, numeric=(0, 1, 2, 3),
    note="计划测试集 99 人（63 MDD / 36 Control）；1 名 Control 因可用 4 s 窗不足被剔除，"
         f"实际进入分析 {test_n} 人（{test_pos} MDD / {test_neg} Control）。"
         "每折训练集为开发集的 4/5，验证集为 1/5，测试集在所有折中完全一致。",
)

design = f"""
<p>目标是在同一预处理、同一特征、同一 XGBoost 参数下，比较 <strong>ECMAD 输入选择</strong>
与四种常见做法。阳性类为 <code>MDD_EC</code>，阴性类为 <code>Control_EC</code>；
<code>Non-MDD_EC</code> 不参与本次主分析。所有记录统一取 22 个 EEG 通道、1–45 Hz
带通、125 Hz 重采样、120 s 截断，并切成 30 个 4 s 非重叠窗；任一步骤中原始
Raw 峰值 &gt; 200 µV 的窗被剔除，至少保留 5 个窗。所有方法共用同一套窗掩码，
以保证比较公平。</p>
{callout('<strong>划分原则。</strong> 受试者级分层：同一受试者的全部 session 始终在同一角色；'
         '测试集只在最终评估时使用；ECMAD 的相位/分支选择只使用开发集 OOF 预测。')}
{split_table}
<figure class="diagram">
  <pre class="mermaid">
flowchart LR
  A["Raw EDF<br/>534 recordings"] --> B["22 ch · 1–45 Hz · 125 Hz<br/>4 s windows · ≤200 µV"]
  B --> C1["Raw"]
  B --> C2["ICA<br/>EOG-correlated IC removal"]
  B --> C3["MWF<br/>one all-channel group"]
  B --> C4["xDAWN<br/>4 ECMAD groups × 2 comps"]
  B --> C5["ECMAD<br/>5 phase gates × specific/coherent"]
  C1 --> D["243 power + 90 connectivity<br/>333 features"]
  C2 --> D
  C3 --> D
  C4 --> D4["component features<br/>352 features"]
  C5 --> D5["specific, coherent, combo<br/>333 / 333 / 666"]
  D --> E["5-fold XGBoost<br/>subject-equal weights"]
  D4 --> E
  D5 --> E
  E --> F["Locked test n=98<br/>OOF-frozen threshold"]
  F --> G["DeLong · bootstrap · McNemar<br/>Wilcoxon · Friedman · calibration"]
  </pre>
  <figcaption><strong>图 1：实验流程。</strong>五种表示共享同一批 4 s 窗；xDAWN 与 ECMAD
  候选在训练折内拟合/选择，测试折不参与。</figcaption>
</figure>
"""
section_1 = section("01", "研究目标与实验设计", design, "design")

# ---- Section 2: cohort ----------------------------------------------------
def demo_cell(group, key):
    row = demo["overall"][group]
    if key == "age":
        return f"{f2(row['age_mean'])} ± {f2(row['age_sd'])}"
    if key == "age_median":
        return f"{f2(row['age_median'])} [{f2(row['age_q1'])}, {f2(row['age_q3'])}]"
    if key == "male":
        return f"{row['male']}/{row['gender_n']} ({pct(row['male'] / row['gender_n'])})"
    if key == "bdi":
        if row["bdi_n"] == 0:
            return "—"
        return (f"{f2(row['bdi_median'])} [{f2(row['bdi_q1'])}, {f2(row['bdi_q3'])}]"
                f" (n={row['bdi_n']})")
    return "—"


def test_cell(group, key):
    row = demo["test"][group]
    if key == "age":
        return f"{f2(row['age_mean'])} ± {f2(row['age_sd'])}"
    if key == "age_median":
        return f"{f2(row['age_median'])} [{f2(row['age_q1'])}, {f2(row['age_q3'])}]"
    if key == "male":
        return f"{row['male']}/{row['gender_n']} ({pct(row['male'] / row['gender_n'])})"
    if key == "bdi":
        if row["bdi_n"] == 0:
            return "—"
        return (f"{f2(row['bdi_median'])} [{f2(row['bdi_q1'])}, {f2(row['bdi_q3'])}]"
                f" (n={row['bdi_n']})")
    return "—"


cohort_rows = [
    ["总体 n", demo["overall"]["control"]["n"], demo["overall"]["mdd"]["n"], "—", "—"],
    ["年龄，均值 ± SD", demo_cell("control", "age"), demo_cell("mdd", "age"),
     pfmt(demo["overall"]["age_p"]), "Mann–Whitney U"],
    ["年龄，中位数 [IQR]", demo_cell("control", "age_median"),
     demo_cell("mdd", "age_median"), "—", "—"],
    ["男性，n/N (%)", demo_cell("control", "male"), demo_cell("mdd", "male"),
     pfmt(demo["overall"]["gender_p"]), "χ² / Fisher"],
    ["BDI_pre，中位数 [IQR]", "—", demo_cell("mdd", "bdi"), "—", "仅 MDD 有记录"],
    ["测试集 n", demo["test"]["control"]["n"], demo["test"]["mdd"]["n"], "—", "锁定测试集"],
    ["测试集年龄", test_cell("control", "age"), test_cell("mdd", "age"),
     pfmt(demo["test"]["age_p"]), "Mann–Whitney U"],
    ["测试集男性", test_cell("control", "male"), test_cell("mdd", "male"),
     pfmt(demo["test"]["gender_p"]), "χ² / Fisher"],
]
cohort_table = table(
    ["变量", "Control", "MDD", "p", "检验"],
    cohort_rows, numeric=(1, 2, 3),
    note=f"全队列 {demo['total']} 人中 {demo['matched']} 人匹配到 TDbrain 元数据。"
         "全队列年龄差异显著（约 5.5 岁），但锁定测试集的年龄与性别差异不显著；"
         "这既是优势（测试集可比）也是限制（训练分布仍有年龄差）。",
)

qc_rows = [
    ["原始记录", f"{qc['n_recordings']}（MDD {qc['by_label']['1']['recordings']} / "
                 f"Control {qc['by_label']['0']['recordings']}）"],
    ["通过 QC", f"{qc['n_passed']}（失败 {qc['n_failed']}，全部为 Control）"],
    ["4 s 窗总数", f"{qc['windows_total']:,}"],
    ["每记录窗数", f"{qc['windows_mean']:.2f} ± {qc['windows_sd']:.2f} "
                   f"（{qc['windows_min']}–{qc['windows_max']}）"],
    ["ICA 删除成分数", f"{qc['ica_min']}–{qc['ica_max']}（均值 {qc['ica_mean']:.2f}）"],
    ["ICA 删除数：Control / MDD", f"{qc['by_label']['0']['ica_mean']:.2f} / "
                                  f"{qc['by_label']['1']['ica_mean']:.2f}"],
    ["MWF 活动通道", "22/22（全部记录）"],
    ["特征维度", "333（243 功率/时域 + 90 相干/PLV）；combo 666"],
    ["模型拟合次数", "5 折 × 19 个候选 = 95 次 XGBoost 拟合"],
]
qc_table = table(["项目", "数值"], qc_rows, numeric=(1,),
                 note="失败记录均因原始 Raw 峰值 >200 µV 的窗过多，剩余可用窗 <5；"
                      "详情见附录。所有方法共用同一窗掩码，避免条件间样本选择差异。")

section_2 = section("02", "数据、队列与预处理质控", f"""
<p>TDbrain 为多中心静息态 EEG 数据集。本次使用 <code>MDD_EC</code> 与
<code>Control_EC</code> 两个目录中已经配对好的 Raw EDF；ECMAD 的 specific/coherent
EDF 也直接取自同目录，未重新拟合分解。所有记录在进入模型前均经过同一套
预处理和伪迹窗筛选。</p>
{cohort_table}
<h3>预处理质控</h3>
{qc_table}
{callout('<strong>需要注意。</strong> 5 条失败记录全部来自 Control，导致测试集从 99 人降到 98 人。'
         'Control 的 ICA 平均删除成分数（1.56）高于 MDD（1.11），提示两组在眼电/伪迹负担上可能存在差异；'
         '这会影响所有依赖伪迹去除的基线，也是 ECMAD coherent 分支需要谨慎解释的原因之一。', 'warn')}
""", "cohort")

# ---- Section 3: methods ---------------------------------------------------
method_rows = [
    ["Raw", "22 通道原始 EEG，1–45 Hz，125 Hz", "333", "—"],
    ["常规 ICA", "FastICA 22 成分；删除与 VPVA/VNVB/HPHL/HNHR EOG 通道 "
                "|r| &gt; 0.5 的成分后重建", "333", "1–3 个成分/记录"],
    ["常规 MWF", "全部 22 通道作为一个 Wiener 组，frequency 模式，取 specific 输出",
     "333", "22/22 通道活动"],
    ["xDAWN", "按 ECMAD 的 4 个 channel group 分别用训练窗标签拟合 xDAWN，每组 2 个成分；"
              "训练折内拟合，验证/测试折只变换", "352", "8 个成分"],
    ["ECMAD", "预计算 specific/coherent EDF；5 个相位门 × {specific, coherent, combo}；"
              "按开发集 OOF AUROC 选择", "333 / 666",
     f"选中 {selected_row['phase_tag']} / {selected_row['branch']}"],
]
method_table = table(["模型", "输入表示", "特征维数", "关键设置"], method_rows,
                     numeric=(2,), note="所有模型共用同一套 333 维特征定义；"
                     "ECMAD combo 将 specific 与 coherent 特征拼接为 666 维。")

stat_rows = [
    ["DeLong 配对 AUROC 检验", "ECMAD vs 每个基线", "z 统计量、双侧 p、95% CI", "主分析"],
    ["分层配对 bootstrap", "2,000 次重采样；同一重采样索引用于所有方法",
     "ΔAUROC / ΔAUPRC / ΔBA / Δ灵敏度 / Δ特异度的 95% CI 与双侧 p", "主分析"],
    ["McNemar 精确检验", "冻结阈值下的配对二分类正确/错误",
     "b、c、discordant、双侧精确 p", "阈值决策"],
    ["Wilcoxon 符号秩", "5 折 AUROC 的配对差", "W、双侧 p、中位 ΔAUROC", "逐折稳定性"],
    ["Friedman 检验", "5 种方法 × 5 折 AUROC", "χ²、p；若显著做 Holm 后验", "整体差异"],
    ["校准分析", "Brier、ECE、MCE、校准截距/斜率", "概率可靠性", "概率质量"],
    ["决策曲线分析", "阈值 0.01–0.99 的净获益", "净获益曲线", "临床效用"],
]
stat_table = table(["统计方法", "设计", "报告量", "用途"], stat_rows,
                   note="所有 4 组配对比较在同一检验族内做 Holm 校正；不同检验族分别校正，"
                        "不跨族合并。5 折 Wilcoxon 的最小可能双侧 p 为 0.0625，检验功效有限。")

section_3 = section("03", "方法与统计计划", f"""
<p>五种方法共享同一套特征提取（243 个功率/时域特征 + 90 个相干/PLV 特征）和
同一套 XGBoost 参数（300 棵树、最大深度 3、学习率 0.05、subsample=1、
colsample=1、reg_lambda=1、hist）。样本权重使每位受试者的总权重相同；
同一受试者的多个 4 s 窗和多个 session 不会因数量多而主导损失。</p>
{method_table}
<h3>ECMAD 输入选择</h3>
<p>ECMAD 不是单一固定配置，而是 15 个候选：5 个相位门
（0.02、0.05、0.1、1.0、3.1 rad）× 3 个分支（specific、coherent、combo）。
每个候选在 5 折的每折训练集上拟合 XGBoost，验证折给出受试者级概率；把
5 个验证折的预测拼成开发集 OOF 预测，按 OOF AUROC 选择唯一候选。测试集
不参与候选选择。选中结果为 <strong>{selected_row['phase_tag']} /
{selected_row['branch']}</strong>（OOF AUROC {f3(selected_row['oof_auroc'])}，
测试集 {f3(selected_row['test_ensemble_auroc'])}）。</p>
{callout('<strong>为什么保留全部 15 个候选？</strong> ECMAD 的核心是“输入选择”，'
         '只报告选中候选会掩盖选择不确定性。报告同时给出全部候选的 OOF 与测试 AUROC，'
         '并明确区分“按 OOF 选择”与“事后按测试集挑最好”两种口径。')}
<h3>统计计划</h3>
{stat_table}
""", "methods")

# ---- Section 4: results ---------------------------------------------------
main_rows = []
for method in METHODS:
    row = metrics[method]
    main_rows.append([
        f'<span class="method-dot" style="background:{COLORS[method]}"></span>{LABELS[method]}',
        f"{f3(row['auroc'])} {cv_text(method, 'auroc')}",
        f"{f3(row['auprc'])} {cv_text(method, 'auprc')}",
        f"{f3(row['balanced_accuracy'])} {cv_text(method, 'balanced_accuracy')}",
        f"{f3(row['brier'])} {cv_text(method, 'brier')}",
        f"{f3(calibration[method]['ece'])}",
    ])
main_table = table(
    ["模型", "AUROC [95% CI]", "AUPRC [95% CI]", "平衡准确率 [95% CI]",
     "Brier [95% CI]", "ECE"],
    main_rows, numeric=(1, 2, 3, 4, 5),
    note="95% CI 来自按类别分层的 2,000 次 bootstrap。ECE 为 10 个等频分箱的"
         "期望校准误差；Brier 越低越好。",
)

threshold_rows = []
for method in METHODS:
    row = metrics[method]
    threshold_rows.append([
        LABELS[method],
        f3(row["sensitivity"]), f3(row["specificity"]),
        f3(row["ppv"]), f3(row["npv"]), f3(row["f1"]),
        f3(row["accuracy"]), f3(row["mcc"]), f3(row["kappa"]),
        f3(row["threshold"]),
    ])
threshold_table = table(
    ["模型", "灵敏度", "特异度", "PPV", "NPV", "F1", "准确率", "MCC", "Kappa", "阈值"],
    threshold_rows, numeric=(1, 2, 3, 4, 5, 6, 7, 8, 9),
    note="阈值来自开发集 OOF 预测的平衡准确率最优值；测试集指标在该冻结阈值下计算。"
         "PPV/NPV 受测试集阳性率（63/98 = 64.3%）影响。",
)

fold_auc_rows = []
for fold in range(1, 6):
    fold_auc_rows.append([fold] + [f3(fold_auc[str(fold)][method]) for method in METHODS])
fold_auc_rows.append(["均值 ± SD"] + [
    mean_sd(*fold_stats(method, fold_auc)[:2]) for method in METHODS])
fold_auc_table = table(["折"] + [LABELS[m] for m in METHODS], fold_auc_rows,
                       numeric=tuple(range(6)),
                       note="每折测试集相同（98 人），差异反映模型拟合波动而非测试集变化。")

fold_ba_rows = []
for fold in range(1, 6):
    fold_ba_rows.append([fold] + [f3(fold_ba[str(fold)][method]) for method in METHODS])
fold_ba_rows.append(["均值 ± SD"] + [
    mean_sd(*fold_stats(method, fold_ba)[:2]) for method in METHODS])
fold_ba_table = table(["折"] + [LABELS[m] for m in METHODS], fold_ba_rows,
                      numeric=tuple(range(6)),
                      note="平衡准确率在每折自己的验证集阈值下计算。")

conf_rows = []
for method in METHODS:
    row = metrics[method]
    conf_rows.append([LABELS[method], row["tn"], row["fp"], row["fn"], row["tp"],
                      f3(row["threshold"])])
conf_table = table(["模型", "TN", "FP", "FN", "TP", "阈值"], conf_rows,
                   numeric=(1, 2, 3, 4, 5),
                   note="测试集 98 人：35 Control / 63 MDD。")

cal_rows = []
for method in METHODS:
    row = calibration[method]
    cal_rows.append([LABELS[method], f3(row["brier"]), f3(row["ece"]),
                     f3(row["mce"]), f3(row["intercept"]), f3(row["slope"])])
cal_table = table(["模型", "Brier", "ECE", "MCE", "校准截距", "校准斜率"],
                  cal_rows, numeric=(1, 2, 3, 4, 5),
                  note="校准模型：logit(y) ~ 截距 + 斜率 × logit(p)。完美校准为截距 0、斜率 1；"
                       "斜率 &gt;1 表示概率分布过窄（欠自信），ECE/MCE 越低越好。")

decision_rows = []
for index, threshold in enumerate(DATA["decision_summary"]["thresholds"]):
    decision_rows.append([
        f"{threshold:.1f}",
        *[f3(DATA["decision_summary"]["methods"][method][index]) for method in METHODS],
        f3(DATA["decision_summary"]["treat_all"][index]),
    ])
decision_table = table(["阈值", *[LABELS[m] for m in METHODS], "全部治疗"],
                       decision_rows, numeric=tuple(range(6)),
                       note="净获益 = TP/N − FP/N × pt/(1−pt)。全部治疗为把所有人都判为 MDD 的净获益；"
                            "不治疗恒为 0。")

results_top = f"""
<h3>4.1 主要判别与阈值指标</h3>
{main_table}
{threshold_table}
<div class="figure-grid">
  {figure("chart-auroc", "图 2：测试集 AUROC 与 95% bootstrap CI", "虚线为 0.5 随机水平。", 380)}
  {figure("chart-metrics", "图 3：平衡准确率、灵敏度与特异度", "ECMAD 灵敏度最高，xDAWN 特异度最高。", 380)}
</div>
{callout(f'<strong>点估计。</strong> xDAWN 的 AUROC 最高（{f3(metrics["xdawn"]["auroc"])}），'
         f'ECMAD 次之（{f3(metrics["ecmad"]["auroc"])}）；ECMAD 的平衡准确率与 xDAWN 并列'
         f'（{f3(metrics["ecmad"]["balanced_accuracy"])}），但灵敏度更高、特异度更低。'
         'MWF 的灵敏度很高但特异度仅 0.343，整体平衡准确率最低。')}

<h3>4.2 ROC 与 PR 曲线</h3>
<div class="figure-grid">
  {figure("chart-roc", "图 4：ROC 曲线", "图例括号内为测试集 AUROC。", 420)}
  {figure("chart-pr", "图 5：Precision–Recall 曲线", "虚线为测试集阳性率 64.3% 的随机基线。", 420)}
</div>

<h3>4.3 逐折稳定性</h3>
<div class="figure-grid">
  {figure("chart-fold-auroc", "图 6：5 折测试 AUROC", "同一测试集、不同训练折模型。", 390)}
  {figure("chart-fold-ba", "图 7：5 折测试平衡准确率", "每折使用自己的验证阈值。", 390)}
</div>
{fold_auc_table}
{fold_ba_table}
{callout(f'ECMAD 的逐折 AUROC 为 {mean_sd(*fold_stats("ecmad", fold_auc)[:2])}，'
         f'标准差 {f2(fold_stats("ecmad", fold_auc)[1])} 为五种方法中最低；'
         f'xDAWN 为 {mean_sd(*fold_stats("xdawn", fold_auc)[:2])}，'
         '折间波动更大。逐折 Wilcoxon 因只有 5 折，最小 p=0.0625，无法在 0.05 水平显著。')}

<h3>4.4 混淆矩阵与阈值决策</h3>
{conf_table}
<div class="figure-grid">
  {figure("chart-confusion", "图 8：测试集混淆矩阵计数", "同一冻结阈值下的 TN/FP/FN/TP。", 390)}
  {figure("chart-mcnemar", "图 9：McNemar 不一致对", "b = ECMAD 对/基线错；c = ECMAD 错/基线对。", 390)}
</div>
{callout('<strong>阈值决策的读法。</strong> ECMAD 在 98 人中判对 86 人（准确率 0.878），'
         '其中 60/63 名 MDD 被判为阳性；代价是 9/35 名 Control 被误判。'
         'xDAWN 判对 82 人（0.837），但特异度更高（31/35）。'
         '若临床场景更重视避免漏诊，ECMAD 的高灵敏度有优势；若更重视避免误诊，xDAWN 更合适。')}

<h3>4.5 概率校准</h3>
{cal_table}
{figure("chart-calibration", "图 10：可靠性曲线", "对角线为完美校准；图例括号内为 Brier / ECE。", 430)}
{callout('<strong>校准不佳。</strong> ECMAD 的 Brier 为 0.166、ECE 为 0.234，校准斜率 3.89，'
         '说明输出的概率偏极端、不能直接当作个体风险。xDAWN 的 Brier 最低（0.139），'
         'Raw 的 ECE 最低（0.124）。若后续用于风险分层，需要在独立数据上做概率校准，'
         '或只使用其排序/阈值决策。', 'warn')}

<h3>4.6 决策曲线</h3>
{figure("chart-decision", "图 11：决策曲线分析", "横轴为阈值概率；纵轴为净获益。", 430)}
{decision_table}
{callout('在阈值 0.6 附近，ECMAD 的净获益最高（0.474），与其冻结阈值 0.606 接近；'
         'xDAWN 在 0.4–0.8 的更宽区间保持较高净获益，且在 0.8 时明显优于 ECMAD。'
         'ECMAD 在阈值 0.8 时净获益为负，说明其概率分布在高阈值端过宽/过极端。')}

<h3>4.7 分数分布</h3>
{figure("chart-score-box", "图 12：按真实类别分组的预测概率分布", "箱线图为 1.5×IQR；散点为离群值。", 430)}
<p>ECMAD 的 MDD 分数整体更高，Control 分数与 MDD 有较大重叠；xDAWN 的 Control 分数更集中，
这与其更高的特异度一致。MWF 的 Control 与 MDD 分布重叠最严重，解释了其低平衡准确率。</p>

<h3>4.8 方法间一致性</h3>
{figure("chart-correlation", "图 13：五种方法测试概率的 Spearman 相关", "相关越高，方法间的独立性越弱。", 430)}
<p>Raw 与 ICA 的相关最高（0.851），说明 ICA 的改动相对温和；ECMAD 与其余方法的相关在
0.56–0.65 之间，提供了不同于 Raw/ICA/MWF 的排序信息。xDAWN 与 ECMAD 的相关为 0.632，
两者并非同一模型的简单变体。</p>
"""
section_4a = section("04", "结果（一）：判别、稳定性与校准", results_top, "results-core")

# ---- Section 5: ECMAD candidates ------------------------------------------
phase_order = ["g0.02", "g0.05", "g0.1", "g1", "g3.1"]
branch_order = ["specific", "coherent", "combo"]
candidate_rows = []
for row in sorted(candidates, key=lambda r: (phase_order.index(r["phase_tag"]),
                                             branch_order.index(r["branch"]))):
    highlight = ' class="selected-row"' if row["candidate"] == selected else ""
    candidate_rows.append([
        f'<span{highlight}>{row["phase_rad"]:g}</span>',
        row["branch"], row["n_features"],
        f3(row["oof_auroc"]), f3(row["test_ensemble_auroc"]),
        "★" if row["candidate"] == selected else "",
    ])
candidate_table = table(
    ["相位门 (rad)", "分支", "特征数", "开发集 OOF AUROC", "测试集集成 AUROC", "选中"],
    candidate_rows, numeric=(2, 3, 4),
    note=f"★ = 按 OOF AUROC 选中的候选（{selected_row['phase_tag']} / {selected_row['branch']}）。"
         f"测试集最好的候选是 {best_test['phase_tag']} / {best_test['branch']}"
         f"（{f3(best_test['test_ensemble_auroc'])}），但其 OOF 为 {f3(best_test['oof_auroc'])}，"
         "不用于选择。",
)

candidate_section = f"""
<p>ECMAD 的 15 个候选在开发集 OOF 上的 AUROC 范围为
{min(row['oof_auroc'] for row in candidates):.3f}–{max(row['oof_auroc'] for row in candidates):.3f}；
测试集 AUROC 范围为 {min(row['test_ensemble_auroc'] for row in candidates):.3f}–
{max(row['test_ensemble_auroc'] for row in candidates):.3f}。OOF 与测试的 Spearman
秩相关为 ρ = {f3(DATA['candidate_rank_correlation']['rho'])} 
(p = {pfmt(DATA['candidate_rank_correlation']['p'])})，说明选择信号有一定可迁移性，
但并不完美。</p>
<div class="figure-grid">
  {figure("chart-cand-oof", "图 14：ECMAD 候选的开发集 OOF AUROC", "行=相位门，列=分支；颜色越深越好。", 380)}
  {figure("chart-cand-test", "图 15：ECMAD 候选的测试集集成 AUROC", "同一批 98 人；仅用于展示，不用于选择。", 380)}
</div>
{figure("chart-cand-scatter", "图 16：候选的 OOF 与测试 AUROC", "★ 为按 OOF 选中的候选；虚线为 y=x。", 440)}
{candidate_table}
{callout('<strong>选择不确定性。</strong> 选中的 0.02 rad / coherent 在 OOF 上最高（0.924），'
         '但测试集 AUROC 0.863，低于同相位的 combo（0.900）和 1.0 rad specific（0.886）。'
         '这是典型的选择乐观性：15 个候选中取最大 OOF 会高估测试表现。'
         '报告主结果坚持使用 OOF 选择，而不是事后按测试集改选。', 'warn')}
"""
section_4b = section("04", "结果（二）：ECMAD 相位与分支选择", candidate_section, "results-ecmad")

# ---- Section 6: statistical tests -----------------------------------------
delong_rows = []
for method in ("raw", "ica", "mwf", "xdawn"):
    row = delong[method]
    delong_rows.append([
        f"ECMAD − {LABELS[method]}", f3(row["delta"]), f3(row["se"]), f2(row["z"]),
        pfmt(row["p"]), pfmt(row["p_holm"]),
        f"[{f3(row['ci_low'])}, {f3(row['ci_high'])}]",
    ])
delong_table = table(
    ["对比", "ΔAUROC", "SE", "z", "p", "Holm p", "95% CI"],
    delong_rows, numeric=(1, 2, 3, 4, 5, 6),
    note="DeLong 配对检验，零假设为两模型 AUROC 相等；CI 为 ΔAUROC ± 1.96×SE。",
)

boot_rows = []
for method in ("raw", "ica", "mwf", "xdawn"):
    auroc_row = bootstrap[("auroc", method)]
    ba_row = bootstrap[("balanced_accuracy", method)]
    boot_rows.append([
        f"ECMAD − {LABELS[method]}",
        f"{f3(auroc_row['delta'])} [{f3(auroc_row['ci_low'])}, {f3(auroc_row['ci_high'])}]",
        pfmt(auroc_row["p"]), pfmt(auroc_row["p_holm"]),
        f"{f3(ba_row['delta'])} [{f3(ba_row['ci_low'])}, {f3(ba_row['ci_high'])}]",
        pfmt(ba_row["p"]), pfmt(ba_row["p_holm"]),
    ])
boot_table = table(
    ["对比", "ΔAUROC [95% CI]", "p", "Holm p", "Δ平衡准确率 [95% CI]", "p", "Holm p"],
    boot_rows, numeric=(1, 2, 3, 4, 5, 6),
    note="2,000 次按类别分层配对 bootstrap；p 为双侧 bootstrap p（Δ≤0 与 Δ≥0 的较小比例×2）。",
)

mcnemar_rows = []
for method in ("raw", "ica", "mwf", "xdawn"):
    row = mcnemar[method]
    mcnemar_rows.append([
        f"ECMAD vs {LABELS[method]}", row["ecmad_correct_baseline_wrong"],
        row["ecmad_wrong_baseline_correct"], row["discordant"],
        pfmt(row["p"]), pfmt(row["p_holm"]),
    ])
mcnemar_table = table(
    ["对比", "b（ECMAD 对/基线错）", "c（ECMAD 错/基线对）", "不一致对", "p", "Holm p"],
    mcnemar_rows, numeric=(1, 2, 3, 4, 5),
    note="McNemar 精确检验，针对冻结阈值下的二分类准确率；不是平衡准确率检验。",
)

wilcoxon_rows = []
for method in ("raw", "ica", "mwf", "xdawn"):
    row = wilcoxon[method]
    wilcoxon_rows.append([
        f"ECMAD vs {LABELS[method]}", f3(row["median_delta"]),
        f2(row["statistic"]), pfmt(row["p"]), pfmt(row["p_holm"]),
    ])
wilcoxon_table = table(
    ["对比", "中位 ΔAUROC（5 折）", "W", "p", "Holm p"],
    wilcoxon_rows, numeric=(1, 2, 3, 4),
    note="Wilcoxon 符号秩检验，n=5 折；最小可能双侧 p 为 0.0625。",
)

friedman = DATA["friedman"]
friedman_text = (f"Friedman 检验：χ² = {f2(friedman['statistic'])}，"
                 f"p = {pfmt(friedman['p'])}，拒绝“五种方法在 5 折上无差异”的零假设。"
                 "但 Holm 校正后的两两 Wilcoxon 均未达到 0.05（最小 p=0.0625），"
                 "因此只能说不存在可定位的显著两两差异，而不能说 ECMAD 显著优于某一基线。")

stat_section = f"""
<p>本节把“性能差异”拆成四个问题：AUROC 是否不同（DeLong / bootstrap）、
冻结阈值下的二分类准确率是否不同（McNemar）、逐折 AUROC 是否稳定不同
（Wilcoxon / Friedman）、以及概率是否需要校准。不同检验回答不同问题，
不能只看其中一个 p 值。</p>
<h3>5.1 DeLong 配对 AUROC 检验</h3>
{delong_table}
{figure("chart-forest", "图 17：ΔAUROC 森林图（DeLong 95% CI）", "正值表示 ECMAD 更高；竖线为 0。", 360)}
{callout('<strong>AUROC 差异均不显著。</strong> ECMAD 相对 Raw/ICA/MWF 的 ΔAUROC 为正，'
         '但 DeLong p 分别为 0.220 / 0.544 / 0.085（Holm 0.661 / 0.661 / 0.339）；'
         '相对 xDAWN 为 −0.032（p=0.329）。置信区间均覆盖 0。')}

<h3>5.2 配对 bootstrap：AUROC 与平衡准确率</h3>
{boot_table}
{figure("chart-bootstrap", "图 18：ΔAUROC 的 bootstrap 分布", "箱线图为 2,000 次配对重采样；竖线为 0。", 380)}
<p>ΔAUROC 的 bootstrap 分布与 DeLong 结论一致；Δ平衡准确率的区间同样覆盖 0，
但 ECMAD 相对 Raw/ICA/MWF 的中位提升更大（约 +0.10 至 +0.22）。</p>

<h3>5.3 McNemar：冻结阈值下的准确率</h3>
{mcnemar_table}
{callout('<strong>准确率差异显著，但需谨慎。</strong> ECMAD 相对 ICA 与 MWF 的 McNemar p '
         '经 Holm 校正后仍显著（0.024 / 0.002），相对 Raw 为边缘（0.071），相对 xDAWN 不显著（0.481）。'
         'McNemar 检验的是总体准确率，而测试集 63/98 为 MDD；ECMAD 的高灵敏度会推高准确率。'
         '平衡准确率与 xDAWN 并列（0.848），因此不能据此宣称 ECMAD 全面优于 xDAWN。', 'warn')}

<h3>5.4 逐折 Wilcoxon 与 Friedman</h3>
{wilcoxon_table}
{callout(friedman_text)}
<p>逐折 AUROC 的方向一致：ECMAD 在 5 折中均高于 Raw/ICA/MWF（中位 Δ 分别为
+0.073 / +0.038 / +0.095），但 5 折 Wilcoxon 的最小 p=0.0625 无法在 0.05 水平显著。
相对 xDAWN，5 折中 ECMAD 的中位 Δ 为 −0.010，方向不稳定。</p>
"""
section_5 = section("05", "详细统计检验", stat_section, "statistics")

# ---- Section 7: discussion ------------------------------------------------
discussion = f"""
<h3>6.1 主要发现</h3>
<p>在完全相同的特征、模型和划分下，ECMAD 的测试 AUROC 点估计高于三种无监督预处理
（Raw、ICA、MWF），但差异未达到统计显著；监督式 xDAWN 的 AUROC 最高，ECMAD 与其
平衡准确率并列，并具有更高的灵敏度和更稳定的逐折表现。ECMAD 的主要优势体现在
<strong>冻结阈值下的高灵敏度</strong>（0.952）和<strong>逐折 AUROC 的低波动</strong>
（0.8625 ± 0.0124），而不是概率校准或 AUROC 的显著提升。</p>

<h3>6.2 为什么选中 coherent 分支？</h3>
<p>自动选择落在 0.02 rad 的 coherent 分支。该分支承载跨通道共享成分，可能包含
生理性相干、眼动/肌电、慢漂移或参考/设备共同模式。其 OOF AUROC 最高（0.924），
说明“共享成分”在该队列中具有很强可分性；但这不等于 ECMAD 分离出了纯净神经信号。
更严格的解释需要独立伪迹标注、EOG/EMG 回归后的敏感性分析，以及跨站点验证。
coherent 分支的高可分性也可能反映 MDD 与 Control 在伪迹负担上的差异
（Control 的 ICA 平均删除成分数更高，提示两组眼电负担不同）。</p>

<h3>6.3 xDAWN 的监督优势</h3>
<p>xDAWN 在训练折内使用诊断标签拟合空间滤波器，本质上是有监督降维；它比
Raw/ICA/MWF/ECMAD 多了标签信息，因此 AUROC 最高并不意外。它仍然输出了
最高的特异度（0.886）和最低的 Brier（0.139），说明“分组 xDAWN + XGBoost”
是一个强基线。但它的逐折 AUROC 波动更大（0.8620 ± 0.0440），且没有 ECMAD 的
输入选择机制。若目标是纯预处理比较，xDAWN 不应与无监督方法完全等价看待。</p>

<h3>6.4 MWF 的过清洁风险</h3>
<p>常规 MWF 把全部 22 通道作为一个 Wiener 组，specific 输出移除了大量共享成分。
结果是灵敏度很高（0.921）但特异度很低（0.343），平衡准确率仅 0.632。
这说明“全通道单组”的 MWF 可能把部分判别性生理信号也当作共享成分移除；
ECMAD 的分组结构（4 个 channel group）比全通道单组更保守。</p>

<h3>6.5 Raw 基线为何不低？</h3>
<p>Raw 的 AUROC 已达 0.805，说明 MDD 与 Control 在原始 EEG 上存在可检测的差异，
也可能混入年龄、站点、设备、伪迹负担等非目标因素。全队列年龄差异显著
（Control 40.3 ± 17.1 vs MDD 45.7 ± 14.0，p &lt; 0.001），虽然锁定测试集的
年龄/性别差异不显著（p=0.830 / 0.831），但训练分布仍有年龄差。任何“ECMAD 提升”
都需要在年龄/站点匹配的子队列中复核。</p>

<h3>6.6 局限</h3>
<ul>
  <li><strong>对比范围：</strong>本次只做 MDD vs 健康 Control；<code>Non-MDD_EC</code> 未参与。</li>
  <li><strong>ECMAD 组件：</strong>使用目录中已有的预计算 specific/coherent EDF，未重新拟合；
      分解参数（相位门、组结构）来自既有数据，无法在本次运行中做敏感性扫描。</li>
  <li><strong>多中心：</strong>TDbrain 为多中心数据，未做站点/设备 harmonization；
      年龄在全队列不平衡，测试集平衡属于随机划分的结果。</li>
  <li><strong>统计功效：</strong>测试集 98 人、5 折；逐折 Wilcoxon 的最小 p=0.0625，
      无法在 0.05 水平显著。AUROC 差异的置信区间较宽。</li>
  <li><strong>阈值与校准：</strong>阈值在开发集 OOF 上按平衡准确率选择；ECMAD 概率校准较差
      （ECE 0.234，斜率 3.89），不能直接解释为个体风险。</li>
  <li><strong>单一划分：</strong>只使用一个固定随机种子和一次 5 折划分；未做重复交叉验证
      或外部验证。</li>
  <li><strong>xDAWN 的监督性：</strong>它使用训练标签，严格说不是“纯预处理”基线；
      其较高 AUROC 应结合这一点解读。</li>
</ul>

<h3>6.7 结论</h3>
<p>在当前 TDbrain MDD vs Control 队列上，ECMAD 的测试 AUROC 点估计优于 Raw、ICA、MWF，
但差异不显著；它与监督式 xDAWN 的平衡准确率并列，并具有更高的灵敏度、更低的逐折
AUROC 波动。ECMAD 自动选择的 0.02 rad coherent 分支提示“共享成分”具有可分性，
但也带来伪迹混淆的风险。要把 ECMAD 作为可信的 MDD 生物标志物方法，下一步需要：
（1）在年龄/站点匹配的子队列中复核；（2）加入伪迹标注/回归的敏感性分析；
（3）做重复交叉验证与外部验证；（4）对概率做校准。当前结果应定位为
<strong>探索性、方法学比较</strong>，而不是临床可用性结论。</p>
"""
section_6 = section("06", "讨论与局限", discussion, "discussion")

# ---- Section 8: reproducibility -------------------------------------------
repro = f"""
<p>本报告可由以下脚本重建。模型训练只运行一次；统计报告读取已保存的逐折预测，
不会重新训练模型。</p>
<pre><code># 1) 训练与基础评估（5 折，固定测试集）
conda run -n eeg_pipeline python scripts/run_tdbrain_ecmad_classifier.py \\
  --stage all --workers 32

# 2) 详细统计分析与报告数据
conda run -n eeg_pipeline python scripts/analyze_tdbrain_ecmad_classifier.py</code></pre>
<table class="manifest">
  <thead><tr><th>产物</th><th>路径</th><th>说明</th></tr></thead>
  <tbody>
    <tr><td>训练脚本</td><td><code>scripts/run_tdbrain_ecmad_classifier.py</code></td><td>数据准备、5 折训练、ECMAD 选择、基础报告</td></tr>
    <tr><td>统计脚本</td><td><code>scripts/analyze_tdbrain_ecmad_classifier.py</code></td><td>DeLong、bootstrap、McNemar、Wilcoxon、Friedman、校准、决策曲线</td></tr>
    <tr><td>逐折预测</td><td><code>results/tdbrain_ec_ecmad_classifier/predictions/</code></td><td>validation_oof.csv、test_folds.csv、test_ensemble.csv</td></tr>
    <tr><td>基础汇总</td><td><code>results/tdbrain_ec_ecmad_classifier/summary/</code></td><td>metrics.csv、paired_contrasts.csv、ecmad_candidates.csv</td></tr>
    <tr><td>统计分析</td><td><code>results/tdbrain_ec_ecmad_classifier/analysis/</code></td><td>report_data.json、delong_tests.csv、mcnemar_tests.csv 等</td></tr>
    <tr><td>本报告</td><td><code>results/tdbrain_ec_ecmad_classifier/report/report.html</code></td><td>自包含 HTML + ECharts + 字体</td></tr>
  </tbody>
</table>
<p class="footnote">运行环境：Python 3.11，mne 1.11.0，xgboost 3.2.0，
scikit-learn 1.8.0，numpy 2.4.6，pandas 2.3.3。随机种子 42。</p>
"""
section_7 = section("07", "可复现性与产物", repro, "repro")

# ---- Appendix -------------------------------------------------------------
appendix_metric_rows = []
for method in METHODS:
    for metric in ("auroc", "auprc", "balanced_accuracy", "sensitivity",
                   "specificity", "ppv", "npv", "f1", "accuracy", "mcc",
                   "kappa", "brier"):
        row = ci_map[(method, metric)]
        appendix_metric_rows.append([
            LABELS[method], metric, f3(metrics[method][metric]),
            f3(row["ci_low"]), f3(row["ci_high"]),
        ])
appendix_metric_table = table(
    ["模型", "指标", "点估计", "95% CI 下限", "95% CI 上限"],
    appendix_metric_rows, numeric=(2, 3, 4),
)

appendix_boot_rows = []
for metric in ("auroc", "auprc", "balanced_accuracy", "sensitivity", "specificity"):
    for method in ("raw", "ica", "mwf", "xdawn"):
        row = bootstrap[(metric, method)]
        appendix_boot_rows.append([
            metric, f"ECMAD − {LABELS[method]}", f3(row["delta"]),
            f3(row["ci_low"]), f3(row["ci_high"]),
            pfmt(row["p"]), pfmt(row["p_holm"]),
        ])
appendix_boot_table = table(
    ["指标", "对比", "Δ", "95% CI 下限", "95% CI 上限", "p", "Holm p"],
    appendix_boot_rows, numeric=(2, 3, 4, 5, 6),
)

appendix_fail_rows = []
for row in qc["failed_details"]:
    appendix_fail_rows.append([row["recording_id"], row["cohort"], row["error"]])
appendix_fail_table = table(
    ["记录", "队列", "原因"], appendix_fail_rows,
    note="5 条失败记录均为 Control；其余 529 条记录进入分析。",
)

appendix = f"""
<details class="appendix" open>
  <summary>附录 A：全部指标的 bootstrap 95% CI</summary>
  {appendix_metric_table}
</details>
<details class="appendix">
  <summary>附录 B：全部配对 bootstrap 结果（5 个指标 × 4 个基线）</summary>
  {appendix_boot_table}
</details>
<details class="appendix">
  <summary>附录 C：失败记录清单</summary>
  {appendix_fail_table}
</details>
<details class="appendix">
  <summary>附录 D：术语与口径</summary>
  <ul>
    <li><strong>OOF</strong>：开发集 5 折交叉验证中，每名受试者恰好一次作为验证折的预测；用于选择 ECMAD 候选与冻结阈值。</li>
    <li><strong>测试集集成</strong>：同一批 98 名测试受试者，由 5 个训练折模型分别预测后取平均概率。</li>
    <li><strong>平衡准确率</strong>：(灵敏度 + 特异度) / 2；对类别不平衡不敏感。</li>
    <li><strong>ECE</strong>：10 个等频分箱内 |平均预测概率 − 实际阳性率| 的加权平均。</li>
    <li><strong>Holm</strong>：同一检验族内 4 个比较的逐步降维多重校正。</li>
  </ul>
</details>
"""

# ---------------------------------------------------------------------------
# Build page
# ---------------------------------------------------------------------------
toc_items = [
    ("design", "01 研究目标与实验设计"),
    ("cohort", "02 数据、队列与预处理质控"),
    ("methods", "03 方法与统计计划"),
    ("results-core", "04 结果：判别、稳定性与校准"),
    ("results-ecmad", "04 结果：ECMAD 相位与分支"),
    ("statistics", "05 详细统计检验"),
    ("discussion", "06 讨论与局限"),
    ("repro", "07 可复现性与产物"),
]
toc = "".join(f'<a href="#{anchor}">{label}</a>' for anchor, label in toc_items)

html = f"""<!-- Generated by Trae Work -->
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ECMAD vs 四种 XGBoost 基线 · TDbrain MDD_EC 实验报告</title>
<style>
{open(Path(__file__).with_name("_report_style.css")).read() if Path(__file__).with_name("_report_style.css").is_file() else ""}
</style>
</head>
<body>
<div class="layout">
  <nav class="toc">
    <div class="toc-title">CONTENTS</div>
    {toc}
    <div class="toc-foot">TDbrain · MDD_EC<br>2026-12-07</div>
  </nav>
  <main>
    {cover}
    {abstract}
    {section_1}
    {section_2}
    {section_3}
    {section_4a}
    {section_4b}
    {section_5}
    {section_6}
    {section_7}
    {appendix}
    <footer>
      <p>本报告由 <code>scripts/build_tdbrain_ecmad_report.py</code> 生成；
      数据与预测来自 <code>results/tdbrain_ec_ecmad_classifier</code>。
      报告中的 p 值与置信区间均为双侧；未对跨检验族做统一校正。</p>
      <p class="footnote">Generated by Trae Work · 2026-12-07</p>
    </footer>
  </main>
</div>
<script src="./_shared/js/echarts.min.js"></script>
<script src="./_shared/js/mermaid.min.js"></script>
<script src="assets/data.js"></script>
<script src="assets/charts.js"></script>
</body>
</html>
"""

(REPORT / "report.html").write_text(html, encoding="utf-8")
(REPORT / "assets" / "data.js").write_text(
    "window.REPORT_DATA = " + json.dumps(DATA, ensure_ascii=False) + ";",
    encoding="utf-8",
)
print("Wrote", REPORT / "report.html")
print("Wrote", REPORT / "assets" / "data.js")
