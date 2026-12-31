"""Create static, aggregate-only figures. No patient names, dates or individual waveforms."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt,ticker,colors
from matplotlib.lines import Line2D

from scripts.icunet_pair.figures import setup
from scripts.icunet_pair.protocol import CH,order_check,as_json,require,sha
from scripts.icunet_pair.source import ensure_cpu
from . import steps,auxiliary,native
from .inventory import checked_files,parser
from .historical import source

INK="#172F43";SOFT="#496376";GRID="#DAE4E9";CTL="#00736F";MDD="#C0441B"
BLUE="#315FA1";BROWN="#AF6912";LIGHT="#F0F5F7";VIOLET="#6E4A97"
EYES={"ec":"EC  闭眼","eo":"EO  睁眼"}
LABEL={0:"对照",1:"MDD"}
COLORS={0:CTL,1:MDD}
METHOD={"raw":"Raw","g01_s":"ECMAD  S","g01_c":"ECMAD  C","g01":"ECMAD  S+C",
        "ic_u":"IC-U-Net  U","ic_r":"IC-U-Net  R","ic":"IC-U-Net  U+R"}


def style():
    setup()
    mpl.rcParams.update({"figure.dpi":105,"axes.spines.bottom":False,"axes.unicode_minus":False,
        "font.size":10.5,"axes.titleweight":"bold","xtick.labelsize":9.7,"ytick.labelsize":9.7,
        "axes.titlesize":11.8,"axes.titlepad":12,"axes.labelsize":10.3,"legend.frameon":False,
        "axes.axisbelow":True,"xtick.major.size":0,"ytick.major.size":0,"mathtext.default":"regular"})


def sheet(h,title,sub,code):
    f=plt.figure(figsize=(12.4,h))
    f.text(.047,1-.30/h,title,color=INK,va="top",fontsize=17,weight="bold")
    f.text(.953,1-.34/h,code,color=SOFT,va="top",ha="right",fontsize=10,weight="bold")
    f.text(.047,1-.72/h,sub,va="top",color=SOFT,fontsize=10.6)
    f.add_artist(Line2D([.047,.953],[1-1.05/h]*2,lw=1,color=GRID,transform=f.transFigure))
    return f


def save(fig,d,name,note):
    path=d/"figures"/(name+".png")
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.text(.047,.22/fig.get_figheight(),note,color=SOFT,fontsize=9.3,va="bottom")
    fig.savefig(path,dpi=180,facecolor="white",metadata={"Title":name})
    plt.close(fig)
    print("SAVED",name,flush=True)


def tidy(ax,axis="y"):
    ax.grid(axis=axis,color=GRID,lw=.7)
    ax.tick_params(axis="both",pad=6)
    ax.set_axisbelow(True)


def read(d,stage,name):
    p=d/stage
    h=json.loads((p/"receipt.json").read_text())
    file=name+".csv"
    require(sha(p/file)==h["hashes"][file],"Unverified plotting input "+file)
    return pd.read_csv(p/file)


def timing(d,r,maps):
    f=sheet(7.6,"同一个 120 秒截点，保留了两组瞬变的不同部分",
            "上图只纳入 121 秒文件，避免整秒处样本量突变。下图纳入全部文件，按实测的最大相邻采样变化定位。","01   /   时间定位")
    g=f.add_gridspec(2,2,top=.775,bottom=.147,left=.096,right=.957,hspace=.65,wspace=.21,height_ratios=[1.25,1])
    for col,state in enumerate(("ec","eo")):
        ax=f.add_subplot(g[0,col]);bx=f.add_subplot(g[1,col])
        t=r[r.state==state]
        ax.set_title(EYES[state]+"    |    22 导瞬时最大绝对电位的记录中位数",loc="left")
        ax.axvspan(120,121,color="#E9F0F4")
        ax.axvline(120,color=INK,ls="--",lw=1)
        ax.axhline(200,color="#798492",lw=1,ls=":")
        tt=112+np.arange(maps.shape[-1])/steps.FS
        for y in (0,1):
            subset=t[t.diagnosis.eq(y)]
            z=subset[subset.seconds==121]
            a=maps[z.index,0]
            ax.plot(tt,np.median(a,axis=0),lw=1.5,color=COLORS[y],label=f"{LABEL[y]}   {len(z)} 份")
            xx=119.05+np.round((subset.jump_s.to_numpy()-119.05)/.02)*.02
            counts=pd.Series(xx).value_counts()
            bx.bar(counts.index+(2*y-1)*.0055,counts.values,color=COLORS[y],width=.011,
                   label=LABEL[y]+f"   {len(subset)} 份")
        ax.set_yscale("log");ax.set_yticks([20,200,2000,10000],["20","200","2,000","10,000"])
        ax.yaxis.set_minor_locator(ticker.NullLocator());ax.set_ylim(7,19000)
        ax.set_xlim(116,121);ax.set_xticks(np.arange(116,122))
        ax.text(120.5,11,"截点之后",ha="center",color=SOFT,fontsize=9)
        ax.text(116.04,231,"200 µV",ha="left",color=SOFT,fontsize=9)
        ax.legend(loc="upper left",fontsize=9.6,handlelength=1.5,ncol=2,columnspacing=.9)
        bx.set_xlim(119.05,120.76);bx.set_ylim(0,175)
        bx.set_title(EYES[state]+"    |    最大斜率时点分布",loc="left")
        bx.axvline(120,lw=1,color=INK,ls="--")
        bx.set_xticks([119.1,119.4,119.7,120.,120.3,120.6])
        bx.set_xlabel("相对文件起点的时间（秒）")
        for k,typ in [(120.016,1),(120.580,0)]:
            bx.text(k+.045 if typ==1 else k-.045,150 if typ==1 else 124,f"{k:.3f} s",
                ha="left" if typ==1 else "right",color=COLORS[typ],weight="bold",fontsize=9.5)
        bx.legend(loc="upper left",fontsize=9.4,ncol=1,handlelength=1.2)
        tidy(ax);tidy(bx)
        if not col:
            ax.set_ylabel("绝对电位（µV，对数刻度）");bx.set_ylabel("记录数 / 20 ms")
    save(f,d,"01_timing","纵虚线为旧实验截点。最大斜率取 22 导相邻差的二范数，时间记在右侧样本。图中标注的是各组中位数。")


def electrodes(d,r,p):
    f=sheet(8.65,"额极常出现最高峰，多数记录也有多导同步异常",
        "按记录先求每 100 ms 的绝对峰值，再取组内中位数。每张图按相同的电位色标显示，时间均为旧实验的末窗。","02   /   导联定位")
    g=f.add_gridspec(2,2,left=.09,right=.885,top=.815,bottom=.118,wspace=.17,hspace=.29)
    pal=colors.LinearSegmentedColormap.from_list("density",["#F2F6F7","#ADCED2","#308584","#155565","#CE6626","#962E1A"])
    norm=colors.LogNorm(10,10000)
    for j,(s,y) in enumerate((("ec",0),("ec",1),("eo",0),("eo",1))):
        ax=f.add_subplot(g[j//2,j%2]);v=r[(r.state==s)&(r.diagnosis==y)]
        value=np.median(p[v.index,:,-40:],axis=0)
        q=ax.imshow(value,aspect="auto",interpolation="nearest",norm=norm,cmap=pal,
              extent=[116,120,21.5,-.5])
        for t in (117,118,119):ax.axvline(t,color="white",lw=.7,alpha=.78)
        for pos in (6.5,11.5,16.5):ax.axhline(pos,color="white",lw=1.1)
        ax.set_xticks([116,117,118,119,120])
        ax.set_yticks(np.arange(22),CH,fontsize=7.6)
        ax.tick_params(pad=4)
        ax.set_title(f"{EYES[s]}    ·    {LABEL[y]}    /    {len(v)} 份",loc="left",color=COLORS[y],fontsize=11.3,pad=8)
        if j>=2:ax.set_xlabel("时间（秒）")
    cax=f.add_axes([.91,.20,.013,.54])
    cb=f.colorbar(q,cax=cax,ticks=[10,50,200,1000,5000,10000])
    cb.ax.set_yticklabels(["10","50","200","1,000","5,000","10,000"])
    cb.ax.minorticks_off();cb.outline.set_visible(False);cb.ax.set_title("µV",fontsize=10)
    save(f,d,"02_electrodes","Fp2 和 Fp1 共占 546 / 1,064 个窗口的最高峰。白色横线分隔 ECMAD 的 4 个导联组。色标按对数变化，超过边界值的区间沿用端点颜色。")


def profiles(args,r):
    """Aggregate normalized, signed profiles at the modal EC and EO event time."""
    d=args.out
    df,_=checked_files(args)
    aux=pd.read_csv(d/"private/auxiliary.csv").set_index("id")
    require(sha(d/"private/auxiliary.csv")==json.loads((d/"auxiliary.json").read_text())["test"],"Aux drift")
    all_curves={"ec":[],"eo":[],"aux":[]}
    clock=float(r.step_s.mode().iloc[0])
    require(np.isclose(clock,120.016),"Changed modal time")
    subset=r[r.step_s==clock];lag=492
    for i in subset.index:
        row=df.loc[i]
        s=native.read(row.path,state=row.state,expect=row.sha,compare=False)
        native.source_check(s)
        f,coef,_,_=steps.locked_fit(s.x)
        require(f["lag_500"]==lag and steps.fit_criteria(f),"Unconfirmed time")
        j=abs(coef).argmax()
        all_curves[row.state].append(s.x[j,-2000:]/coef[j])
        if row.state=="ec":
            a=aux.loc[row.id]
            require(a.lag==lag and a.eligible,"Inconsistent independent clock")
            k=int(a.peak_sample)
            before=np.median(s.signals[-6:,k-55:k-10],axis=1)
            j=abs(before).argmax()
            all_curves["aux"].append(s.signals[-6+j,-2000:]/before[j])
    lines={k:np.median(np.stack(v),axis=0) for k,v in all_curves.items()}
    require([len(all_curves[k]) for k in ("ec","eo","aux")]==[61,72,61],"Different population")
    lines.update(seconds=np.arange(2000)/250+113,
                dc_model=np.pad(auxiliary.offsets(121,"reflect_limited")[lag-1],(1500,0),constant_values=1),
                eeg_model=steps.library()[lag-1])
    out=pd.DataFrame(lines)
    out.to_csv(d/"evidence/modal_trace.csv",index=False,float_format="%.12g")
    return out


def mechanism(d,z):
    f=sheet(7.8,"同一归零时点，在辅助通道和 EEG 上留下两种波形",
         "选取模型时点最常见的一组记录。按每份记录绝对偏置最大的通道归一化，显示有符号的组内中位数。","03   /   机制核验")
    g=f.add_gridspec(2,2,top=.78,bottom=.155,left=.09,right=.965,wspace=.19,hspace=.60)
    x=(z.seconds-120.016)*1000
    for j in range(4):
        ax=f.add_subplot(g[j//2,j%2])
        ax.axhline(0,c=SOFT,lw=.8)
        ax.axvline(0,c=INK,lw=.9,ls=":")
        ax.axvline(-16,c=SOFT,lw=.9,ls="--")
        if j==0:
            ax.plot(x,z.aux,lw=2.6,c=CTL,label="EC 辅助通道   61 份")
            ax.plot(x,z.dc_model,c=INK,ls="--",lw=1.2,label="仅重采样的阶跃")
            ax.set_xlim(-95,145);ax.set_ylim(-.24,1.3)
            ax.set_title("A    保留直流偏置的辅助通道",loc="left")
            ax.set_ylabel("相对阶跃幅度")
        elif j==1:
            ax.plot(x,z.ec,lw=2.8,c=BLUE,label="EC   61 份")
            ax.plot(x,z.eo,lw=1.4,c=MDD,ls="--",label="EO   72 份")
            ax.plot(x,z.eeg_model,c=INK,ls=":",lw=1.1,label="滤波阶跃")
            ax.set_xlim(-600,600);ax.set_ylim(-.58,.84)
            ax.set_title("B    头皮 EEG 的双相瞬变",loc="left")
        elif j==2:
            ax.plot(x,z.ec*100,lw=2,c=BLUE,label="EC")
            ax.plot(x,z.eo*100,lw=1.5,c=MDD,label="EO",alpha=.86)
            ax.plot(x,z.eeg_model*100,c=INK,lw=1.3,ls="--",label="未用该段估计幅度的预测")
            ax.set_xlim(-3900,-650);ax.set_ylim(-8.5,6.6)
            ax.set_title("C    放大归零前的振荡",loc="left")
            ax.set_ylabel("相对阶跃幅度（%）")
        else:
            ax.plot(x,z.aux,lw=1.8,c=CTL,marker="o",ms=3,label="EC 辅助通道")
            ax.plot(x,z.dc_model,lw=1.15,c=INK,linestyle="--",label="重采样振铃预测")
            ax.set_xlim(40,151);ax.set_ylim(-.012,.018)
            ax.set_yticks([-.01,0,.01],["−0.01","0","0.01"])
            ax.set_title("D    放大归零后仍可见的交替振铃",loc="left")
        ax.legend(loc="upper right",fontsize=9.2,ncol=1 if j==0 else (3 if j in (1,2) else 2),
                  columnspacing=1.,handlelength=2)
        ax.set_xlabel("相对估计归零点的时间（ms）")
        tidy(ax)
    save(f,d,"03_mechanism","归零时点为 120.016 s（点线），实验截点为 120.000 s（虚线）。A、D 仅使用 EC 的 6 个辅助通道。B、C 使用 22 路头皮 EEG。")


def controls(d):
    src=read(d,"evidence","controls").iloc[0]
    require(src["n"]==598 and src["cut_n"]==597,"Unexpected technical population")
    v=pd.read_csv(d/"private/bdf_controls.csv")
    v=v[v.plateau>0]
    a=pd.read_csv(d/"private/cessation.csv")
    z=read(d,"evidence","spread")
    f=sheet(7.6,"去除归零平台后，绝大多数对照记录不再出现末端高幅",
        "BDF 技术对照来自同一数据资源的其他受试者。圆点为记录中位数，线段为第 5 至第 95 百分位。横轴均采用对数刻度。","04   /   配对干预")
    g=f.add_gridspec(2,2,top=.775,bottom=.155,left=.137,right=.947,hspace=.74,wspace=.56)
    rows=[[("保留平台",v.max_retained_uv,MDD),("末值延伸",v.max_held_uv,CTL),("先裁再滤",v.max_cropped_uv,CTL)],
          [(nm, a.loc[a.eligible&a.group.eq(k),"ratio"],col) for nm,k,col in
           (("目标 EDF","target",MDD),("提前 5 秒","sham",SOFT),("加零平台","plateau",MDD),("跳变后续录","ongoing",CTL))]]
    c=pd.read_csv(d/"private/calibration.csv")
    rows.append([(str(x)+" s",c["until_"+str(x)].dropna(),MDD if x>=116 else CTL) for x in (120,116,112,108)])
    data=pd.read_csv(d/"private/recordings.csv")
    rows.append([(label,1-data[k],C) for label,k,C in [("四阶 IIR","explained_before",CTL),
                        ("六阶 IIR","iir6_before",SOFT),("二阶 IIR","iir2_before",SOFT),("FIR","fir_before",SOFT)]])
    titles=["A    末 4 秒峰值（598 份 BDF）","B    跳变后 / 跳变前的局部波动",
            "C    截点之前仍可见的最大差异（597 份 BDF）","D    不同候选滤波器的预测误差（1,064 份 EDF）"]
    for j,values in enumerate(rows):
        ax=f.add_subplot(g[j//2,j%2]);ax.set_title(titles[j],loc="left")
        limits=[(10,110000),(.003,8),(.0006,1e5),(.00003,8)][j]
        ax.set_xscale("log");ax.set_xlim(*limits)
        ticks=[([10,100,1000,10000],["10","100","1,000","10,000"]),
               ([.01,.1,1],["0.01","0.1","1"]),([.001,.1,10,1000],["0.001","0.1","10","1,000"]),
               ([.0001,.001,.01,.1,1],["0.0001","0.001","0.01","0.1","1"])][j]
        ax.set_xticks(*ticks);ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_yticks(range(len(values)),[name for name,_,_ in values])
        ax.set_ylim(len(values)-.5,-.5)
        for i,(label,series,col) in enumerate(values):
            lo,m,hi=np.quantile(series,[.05,.5,.95])
            ax.hlines(i,lo,hi,lw=2.5,color=col)
            ax.scatter(m,i,s=56,c=col,edgecolor="white",zorder=3)
            val=f"{m:,.1f}" if m>10 else f"{m:.3g}"
            ax.annotate(val,(hi,i),xytext=(5,0),textcoords="offset points",va="center",fontsize=9.6,color=col)
        if j in (0,1):
            ax.axvline([200,1][j],ls=":",lw=1,color=SOFT)
        ax.set_xlabel(["峰值（µV）","去趋势后标准差之比","两种处理的最大绝对差（µV）","残差能量 / 实测能量"][j])
        tidy(ax,"x")
    save(f,d,"04_controls","B 比较了目标数据与提前时点（各 1,036 份），以及同幅跳变后归零与保留波动的模拟（各 591 份）。D 不包含时点估计所用的中心区域。")


def frozen(d):
    df=read(d,"injections","changes").query("group=='all'")
    f=sheet(6.45,"只移动模拟归零时点，冻结模型的 MDD 输出随之移动",
      "98 人，106 对访次。两次模拟使用相同的背景波形、各导联估计偏置、模型参数和 SHAP 参考样本。","05   /   模型响应")
    g=f.add_gridspec(1,2,left=.167,right=.958,top=.705,bottom=.19,wspace=.45)
    order=list(METHOD)
    for j,s in enumerate(("ec","eo")):
        ax=f.add_subplot(g[0,j])
        z=df[df.task==s].set_index("condition").loc[order]
        ax.set_title(EYES[s],loc="left")
        for i,r in enumerate(z.itertuples()):
            if r.Index in ("g01","ic"):
                ax.axhspan(i-.4,i+.4,color=LIGHT,zorder=0)
            ax.hlines(i,r.late,r.early,lw=2,color="#8C9FAA")
            ax.scatter(r.late,i,s=56,c=CTL,zorder=3)
            ax.scatter(r.early,i,s=56,c=MDD,zorder=3)
            ax.text(r.late-.035,i,f"{r.late:.3f}",ha="right",va="center",color=CTL,fontsize=9.6)
            ax.text(r.early+.035,i,f"{r.early:.3f}",ha="left",va="center",color=MDD,fontsize=9.6)
        ax.set_yticks(np.arange(len(order)),[METHOD[k] for k in order],fontsize=9.8)
        for label,k in zip(ax.get_yticklabels(),order):
            if k in ("g01","ic"):label.set_weight("bold");label.set_color(INK)
        ax.set_ylim(6.52,-.52);ax.set_xlim(-.012,1.072)
        ax.axvline(.5,c=SOFT,lw=.9,ls="--")
        ax.set_xticks(np.linspace(0,1,6));ax.set_xlabel("受试者等权的 MDD 模型平均输出")
        tidy(ax,"x")
    f.legend(handles=[Line2D([],[],marker="o",c=c,ls="none",label=s) for c,s in [
        (CTL,"较晚归零    120.578 s"),(MDD,"较早归零    120.016 s")]],loc="upper right",
           bbox_to_anchor=(.97,.803),ncol=2,fontsize=10)
    save(f,d,"05_frozen","S 为 specific，C 为 coherent，U 为 IC-U-Net 输出，R 为输入减去 U 的残差。浅底色表示双分量联合输入。分数用于比较模型反应，未经临床风险校准。")


def run(args):
    ensure_cpu();style()
    d=args.out
    r=source(args)
    with np.load(d/"private/localization.npz",allow_pickle=False) as a:
        require(np.array_equal(r.id,a["ids"]),"Trace order changed")
        order_check(a["ch"])
        timing(d,r,a["curves"])
        electrodes(d,r,a["peak100ms"])
    z=profiles(args,r)
    mechanism(d,z);controls(d);frozen(d)
    files=[*sorted((d/"figures").glob("0[1-5]*.png")),d/"evidence/modal_trace.csv"]
    as_json(d/"figures/origin.json",dict(code=sha(__file__),hashes={str(p.relative_to(d)):sha(p) for p in files}))


if __name__=="__main__":
    run(parser().parse_args())
