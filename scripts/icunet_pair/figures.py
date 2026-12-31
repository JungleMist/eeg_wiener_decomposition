"""Render publication-scale figures only from the verified, aggregate CSV files."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import colors,font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

LABELS={"raw":"Raw", "ic_u":"IC-U-Net   U", "ic_r":"IC-U-Net   R",
        "g01_s":"ECMAD   S", "g01_c":"ECMAD   C", "ic":"IC-U-Net   U+R","g01":"ECMAD   S+C"}
FIVE=list(LABELS)[:5]
SEVEN=list(LABELS)
INK="#152f42"
SOFT="#546c7d"
LIGHT="#d8e2e7"
PALETTE=["#506883","#007a79","#128e92","#a44821","#c26c2e","#007a79","#a44821"]
COLORS=dict(zip(SEVEN,PALETTE))
HOLD="#005c72"
DEV="#7696ab"


def setup():
    fonts=set(f.name for f in font_manager.fontManager.ttflist)
    cs=next((n for n in ("Hiragino Sans GB","Source Han Sans CN","Noto Sans CJK SC",
                         "Microsoft YaHei","STHeiti") if n in fonts),None)
    if not cs:
        raise RuntimeError("A Chinese font is required to render figures")
    mpl.rcParams.update({"font.family":["DejaVu Sans",cs],"font.size":10,
        "axes.titlesize":11,"axes.titlecolor":INK,"text.color":INK,"axes.labelcolor":INK,
        "axes.edgecolor":LIGHT,"xtick.color":SOFT,"ytick.color":SOFT,"axes.labelpad":8,
        "xtick.labelsize":9,"ytick.labelsize":10,"figure.facecolor":"white",
        "axes.facecolor":"white","pdf.fonttype":42,"svg.fonttype":"path",
        "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False})


def output(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path.with_suffix(".png"),dpi=190,facecolor="white")
    plt.close(fig)


def title(fig,heading,sub):
    fig.text(.03,.958,heading,fontsize=16,va="top",fontweight="bold")
    fig.text(.03,.893,sub,fontsize=10.2,va="top",color=SOFT)


def notes(fig,s):
    fig.text(.03,.035,s,fontsize=9.2,va="bottom",color=SOFT)


def interval_axis(ax,table,key,caption,conditions,first=True,line=0,domain=None):
    y=np.arange(len(conditions))
    for j,c in enumerate(conditions):
        color=COLORS[c]
        for split,offset in [("test",-.12),("dev",.12)]:
            r=table.loc[split,c]
            lo,v,hi=r[key+"_lo"],r[key],r[key+"_hi"]
            at=j+offset
            shade=color if split=="test" else DEV
            ax.plot([lo,hi],[at,at],lw=2 if split=="test" else 1.3,color=shade,zorder=2,
                    solid_capstyle="round")
            ax.plot(v,at,"o" if split=="test" else "D",mfc=shade if split=="test" else "white",
                    mec=shade,ms=6.4 if split=="test" else 4.,zorder=3)
    if domain is not None:
        ax.set_xlim(domain)
    ax.axvline(line,ls=(0,(3,3)),color=SOFT,lw=1,zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=LIGHT,alpha=.75,lw=.6)
    ax.set_yticks(y,[LABELS[c] for c in conditions] if first else [""]*len(y))
    ax.set_ylim(len(y)-.45,-.60)
    ax.tick_params(axis="both",length=0,pad=6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
    ax.set_title(caption,pad=13)
    if first:
        for label,c in zip(ax.get_yticklabels(),conditions):
            label.set_color(COLORS[c])


def physiology(summary,dest):
    signal=summary["signal"].set_index(["split","condition"])
    sh=summary["attribution"].query("task=='state'").set_index(["split","condition"])
    drop=summary["comparisons"].query("task=='state' and comparison=='ablation' and "
                                      "comparator=='no_post_alpha'").set_index(["split","method"])
    fig,ax=plt.subplots(1,4,figsize=(13.6,5.6),gridspec_kw=dict(width_ratios=[1,1,1,1.15]))
    fig.subplots_adjust(left=.118,right=.975,top=.726,bottom=.175,wspace=.24)
    title(fig,"闭眼后，枕部 α 的增强如何进入分类判断",
          "实心圆为留出集 98 人，空心菱形为开发集折外 391 人。区间为按诊断分层、整人配对重采样 5,000 次的 95% 区间。")
    for i,(data,k,caption,domain) in enumerate([
            (signal,"db","O1/O2 α 增强 · dB",None),
            (signal,"oz_r","与实测 Oz 反应的秩相关",(-.075,1.04)),
            (sh,"signed_occ","枕部 α 归因差 · logit",None),
            (drop,"gain","去掉后部 α 后的损失增量",None)]):
        interval_axis(ax[i],data,k,caption,FIVE,i==0,domain=domain)
    notes(fig,"左两列来自绝对功率。右两列来自闭眼为正类的同一任务。归因差只含 O1/O2 相对 α 两列，删除实验覆盖后部的 11 列。")
    output(fig,dest/"01_evidence")


def diagnosis(summary,dest):
    tab=summary["performance"].query("run=='full' and sample=='standard'")
    fig,axes=plt.subplots(1,4,figsize=(13.6,6.3))
    fig.subplots_adjust(left=.13,right=.975,top=.745,bottom=.15,wspace=.24)
    title(fig,"MDD 分类与跨眼状态迁移",
          "横轴为受试者 AUROC。每列使用相同受试者划分。实心圆为留出集，空心菱形为开发集折外预测，横线为 95% 配对自助区间。")
    for i,(t,k,text) in enumerate([("ec","auc","闭眼训练 → 闭眼"),("eo","auc","睁眼训练 → 睁眼"),
                                  ("ec","cross_auc","闭眼训练 → 睁眼"),("eo","cross_auc","睁眼训练 → 闭眼")]):
        s=tab[tab.task==t].set_index(["split","condition"])
        interval_axis(axes[i],s,k,text,SEVEN,i==0,.5,(.24,1.01))
        axes[i].set_xticks([.3,.5,.7,.9])
    notes(fig,"虚线为 0.5。迁移时沿用原状态的训练标准化与树模型。疾病标签保持不变，不以眼状态分类能力替代诊断效用。")
    output(fig,dest/"02_diagnosis")


def scalp(summary,dest):
    # Schematic top view. No spatial interpolation or inferred source locations.
    xy=dict(Fp1=(-.32,.85),Fp2=(.32,.85),F7=(-.8,.48),F3=(-.41,.49),
            Fz=(0,.52),F4=(.41,.49),F8=(.8,.48),FC3=(-.43,.246),FC4=(.43,.246),
            T7=(-.9,0),C3=(-.44,0),Cz=(0,0),C4=(.44,0),T8=(.9,0),
            CP3=(-.43,-.25),CP4=(.43,-.25),CPz=(0,-.27),P3=(-.4,-.49),
            P4=(.4,-.49),Pz=(0,-.52),O1=(-.32,-.84),O2=(.32,-.84))
    signal=summary["channel_effects"].query("split=='test' and band=='alpha'")
    phi=summary["features_shap"].query("split=='test' and task=='state' and "
                                       "family=='power' and band=='alpha'")
    arrays=[]
    for b in FIVE:
        d=signal[signal.condition==b].set_index("channel").loc[list(xy),"db"]
        s=phi[phi.condition==b].set_index("channel_pair").loc[list(xy),"mean_abs"]
        arrays.append([d.to_numpy(),100*s.to_numpy()/s.sum()])
    v=np.array(arrays)
    fig,axes=plt.subplots(2,5,figsize=(13.6,7))
    fig.subplots_adjust(left=.068,right=.895,bottom=.115,top=.775,wspace=.035,hspace=.15)
    title(fig,"同一位置的信号反应与模型归因","留出集 98 人，鼻尖朝上。每个圆点对应一个真实电极。示意位置未做空间插值。")
    names=["α 增强 · dB","α 归因占比 · %"]
    for row in (0,1):
        data=v[:,row,:]
        if row==0 and data.min()<0:
            norm=colors.TwoSlopeNorm(vcenter=0,vmin=np.floor(data.min()),vmax=np.ceil(data.max()))
            cmap=mpl.colormaps["RdBu_r"]
        else:
            norm=colors.Normalize(vmin=0,vmax=np.ceil(data.max()))
            cmap=colors.LinearSegmentedColormap.from_list("tint",["#e8f0f3","#6db9b5","#06475d"])
        for j,b in enumerate(FIVE):
            ax=axes[row,j]
            ax.axis("off")
            ax.set_aspect("equal")
            ax.set_xlim(-1.16,1.16)
            ax.set_ylim(-1.1,1.14)
            ax.add_patch(Circle((0,0),1,fill=False,linewidth=1.1,edgecolor="#b8cbd2"))
            ax.plot([-.115,0,.115],[.993,1.103,.993],color="#b8cbd2",lw=1.1)
            if row==0:
                ax.set_title(LABELS[b],color=COLORS[b],pad=9)
            for i,(ch,(x,y)) in enumerate(xy.items()):
                shade=cmap(norm(data[j,i]))
                lum=.2126*shade[0]+.7152*shade[1]+.0722*shade[2]
                ax.scatter([x],[y],s=218,c=[shade],marker="o",linewidths=0)
                ax.text(x,y,ch,fontsize=6.15,ha="center",va="center",color="white" if lum<.53 else INK)
        y=.61 if row==0 else .26
        fig.text(.027,y,names[row],rotation=90,va="center",ha="center",color=INK)
        cb=fig.add_axes([.915,y-.126,.012,.255])
        cbar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cb)
        cbar.outline.set_visible(False)
        cbar.locator=MaxNLocator(nbins=5)
        cbar.update_ticks()
    notes(fig,"上排为闭眼相对睁眼的每导绝对 α 功率变化。下排分母只含各自模型的 22 个相对 α 功率特征，按平均绝对 SHAP 归一化，不含其他特征。")
    output(fig,dest/"03_alpha_map")


def increment(probes,dest):
    group=["posterior10","posterior6","focal10","frontal_pulse"]
    subtitles=["后部 10 Hz","后部 6 Hz","单导 10 Hz","眨眼样脉冲"]
    fig,axes=plt.subplots(2,4,figsize=(13.6,7.3))
    fig.subplots_adjust(left=.119,right=.978,top=.757,bottom=.133,hspace=.41,wspace=.20)
    title(fig,"指定输入进入了哪条分支，分类器怎样响应",
          "每人取首次可用睁眼记录，98 人、4 种探针、两种极性。圆点为按人均值，横线为 95% 配对自助区间。")
    for row,(sheet,key,label) in enumerate([("probe_signal","gain","投影增益"),("probe_model","delta_logit","闭眼 logit 变化")]):
        full=probes[sheet]
        z=full[full.condition.isin(FIVE)]
        lo=min(0,z[key+"_lo"].min())
        hi=max(0,z[key+"_hi"].max())
        pad=(hi-lo)*.065
        for j,kind in enumerate(group):
            subset=z[z.probe==kind].set_index("condition")
            ax=axes[row,j]
            if row==0:
                ax.set_title(subtitles[j],pad=14)
            for i,b in enumerate(FIVE):
                d=subset.loc[b]
                ax.plot([d[key+"_lo"],d[key+"_hi"]],[i,i],color=COLORS[b],lw=2.1)
                ax.plot(d[key],i,"o",color=COLORS[b],ms=6)
            ax.axvline(0,color=SOFT,lw=1,ls="--")
            if not row:
                ax.axvline(1,color=LIGHT,lw=1,ls="--",zorder=0)
            ax.grid(axis="x",lw=.6,color=LIGHT)
            ax.set_axisbelow(True)
            ax.set_xlim(lo-pad,hi+pad)
            ax.set_ylim(4.5,-.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_yticks(range(5),[LABELS[b] for b in FIVE] if j==0 else [""]*5)
            ax.tick_params(length=0,pad=5)
        fig.text(.119,.80 if row==0 else .438,label,fontsize=10.6,color=HOLD)
    notes(fig,"上排是已知增量在输出变化中的有符号投影，允许负值或超过 1。下排固定原分类器。探针是理想化波形，不能替代真实源标签。")
    output(fig,dest/"04_increment")


def temporal(boundary, pos, dest):
    profile = boundary["amplitude"].groupby(["source", "window"])[["over200", "n"]].sum()
    t = pos["position"].query("split=='test'").set_index(["task", "condition", "subset"])
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 5.5),
                            gridspec_kw={"width_ratios":[1.28, 1, 1]})
    fig.subplots_adjust(left=.076, right=.977, top=.725, bottom=.225, wspace=.29)
    title(fig, "记录末端与诊断分数", "左图为全部 1,060 条记录。右两图为同一批 98 名留出者，三个等长时段分别拟合，纵轴范围相同。")
    ax = axs[0]
    for j, (source, label) in enumerate([("edf", "源文件"), ("processed", "共同处理后")]):
        z = profile.loc[source]
        y = 100*z.over200/z.n
        color = [INK, "#94642c"][j]
        ax.plot(4*z.index-2, y, ["o-","s--"][j], color=color, ms=3.3, lw=1.5, label=label)
        ax.text(111, y.iloc[-1]+(2 if j==0 else -4), f"{y.iloc[-1]:.1f}%", ha="right",
                va="center", color=color, fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_xlim(-1, 121)
    ax.set_xticks([0,30,60,90,120])
    ax.set_xlabel("记录时间 · 秒")
    ax.set_title("任一导超过 200 μV 的记录占比 · %", pad=15)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    for j, (task, label) in enumerate([("ec","闭眼 MDD"), ("eo","睁眼 MDD")]):
        ax=axs[j+1]
        for k, (c, name) in enumerate([("raw","Raw"), ("ic","IC-U-Net 联合"), ("g01","ECMAD 联合")]):
            y=np.array([t.loc[(task,c,p),"auc"] for p in ["first80","all80","last80"]])
            ax.plot(np.arange(3), y, marker=["o","s","^"][k], ls=["-","--","-."][k],
                    lw=1.8, ms=6, color=COLORS[c], label=name)
        ax.set_xticks([0,1,2], ["前 80 秒","中间 80 秒","后 80 秒"])
        ax.set_xlim(-.2,2.2)
        ax.set_ylim(.50,1.005)
        ax.set_yticks([.5,.6,.7,.8,.9,1])
        ax.set_title(label+" · AUROC", pad=15)
        if j==0:
            ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    for ax in axs:
        ax.grid(axis="y", lw=.7, color=LIGHT)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
    notes(fig, "各时段起点为第 0、20、40 秒，相邻时段重叠 60 秒。比较时保留同人配对，区间见下表。时段对照为探索性分析。")
    output(fig, dest/"05_timing")


def main(root):
    setup()
    dest=root/"figures"
    data={}
    for d in ("summary","probe_summary","boundary_summary","position_summary"):
        folder=root/d
        checks={"summary":("complete.json","files"),"probe_summary":("probe_receipt.json","hashes"),
                "boundary_summary":("boundary.json","hashes"),"position_summary":("receipt.json","hashes")}[d]
        meta=json.loads((folder/checks[0]).read_text())
        for name,h in meta[checks[1]].items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=h:
                raise ValueError("Mismatched table "+name)
        data[d]={p.stem:pd.read_csv(p) for p in folder.glob("*.csv")}
    physiology(data["summary"],dest)
    diagnosis(data["summary"],dest)
    scalp(data["summary"],dest)
    increment(data["probe_summary"],dest)
    temporal(data["boundary_summary"],data["position_summary"],dest)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    main(cli.parse_args().root)
