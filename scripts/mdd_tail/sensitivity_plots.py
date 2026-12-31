"""Visualize sensitivity estimates from checked, aggregate-only result tables."""
from __future__ import annotations
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from scripts.icunet_pair.protocol import require
from .origin_plots import (style,sheet,read,save,tidy,INK,SOFT,GRID,CTL,MDD,BLUE,
                           BROWN,LIGHT,VIOLET,EYES,METHOD)
from .inventory import parser
from .paired_difference import gates


def intervals(ax,y,row,key,c,marker="o",lw=1.55):
    mid,lo,hi=[row[key+s] for s in ("","_lo","_hi")]
    require(np.isfinite([mid,lo,hi]).all() and lo<=mid<=hi,"Invalid interval")
    ax.plot([lo,hi],[y,y],lw=lw,color=c,zorder=3)
    ax.plot(mid,y,marker,ms=6,color=c,mec="white",mew=.55,zorder=4)


def legend(f,pairs,top,x=.046,ncol=None):
    handles=[Line2D([],[],marker=m,color=c,lw=1.4,label=k) for k,c,m in pairs]
    f.legend(handles=handles,loc="upper left",bbox_to_anchor=(x,top),ncol=ncol or len(handles),
             fontsize=9.85,handlelength=1.7,handletextpad=.55,columnspacing=1.9,borderaxespad=0)


def panel(ax,n,lim,labels):
    ax.set_yticks(range(n),labels)
    for k in range(n):
        if k%2==0:
            ax.axhspan(k-.48,k+.48,color=LIGHT,zorder=-2)
    ax.set_ylim(n-.46,-.46)
    ax.set_xlim(*lim)
    ax.axvline(0,c=SOFT,lw=.96,ls="--",zorder=2)
    tidy(ax,"x")


def paired(d):
    gates(d/"paired_summary")
    a=read(d,"paired_summary","contrasts").query(
       "mode=='refit' and split=='test' and first==second").set_index(["task","first","left","right"])
    q=read(d,"periods","gaps").set_index(["arm","split","mode"])
    f=sheet(8.5,"去末端重训后，诊断与眼状态呈现不同变化",
       "上图以等长前裁为对照。下图比较枕区 α 有符号归因与 Oz 反应的相关差，正值代表 ECMAD 相关更高。","06   /   配对重训")
    g=f.add_gridspec(1,3,top=.77,bottom=.563,left=.155,right=.949,wspace=.15)
    legend(f,[("各去 4 秒",MDD,"o"),("各去 8 秒",BLUE,"D")],.847,x=.15)
    f.text(.948,.831,"ΔAUROC   =   尾裁后重训  −  前裁后重训",ha="right",color=SOFT,fontsize=10)
    seq=["raw","g01","ic"]
    for i,(t,name) in enumerate([("ec","闭眼诊断"),("eo","睁眼诊断"),("state","闭眼与睁眼")]):
        ax=f.add_subplot(g[0,i])
        ax.set_title(name,loc="left")
        for j,m in enumerate(seq):
            for k,offset,c,mk in [(4,-.15,MDD,"o"),(8,.15,BLUE,"D")]:
                x=a.loc[(t,m,"drop"+str(k),"keep"+str(k))]
                intervals(ax,j+offset,x,"delta_auc",c,mk)
        panel(ax,3,(-.30,.108),[METHOD[k] for k in seq] if i==0 else [""]*3)
        ax.set_xticks([-.3,-.2,-.1,0,.1]);ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax=f.add_axes([.155,.126,.793,.275])
    names=["原始 120 秒","去开头 4 秒","去末端 4 秒","去开头 8 秒","去末端 8 秒"]
    pairs=[("留出重训  98 人",MDD,"o"),("留出冻结  98 人",BLUE,"D"),("开发折外重训  391 人",CTL,"s")]
    f.text(.047,.47,"同一批数据，重新拟合决策树后归因差距会变",ha="left",va="center",weight="bold",color=INK,fontsize=12)
    legend(f,pairs,.485,x=.415)
    for j,arm in enumerate(["baseline","keep4","drop4","keep8","drop8"]):
        for i,(split,mode) in enumerate([("test","refit"),("test","frozen"),("dev","refit")]):
            a=q.loc[arm,split,mode]
            y=j+(i-1)*.244
            intervals(ax,y,a,"gap",pairs[i][1],pairs[i][2])
    panel(ax,5,(-.25,1.05),names)
    ax.set_xticks(np.arange(-.2,1.01,.2))
    ax.set_xlabel("Spearman 相关系数之差    ECMAD S+C  −  IC-U-Net U+R")
    save(f,d,"06_paired","横线为 5,000 次按人配对重采样的 95% 区间。上图均为 98 人留出结果。冻结沿用原始模型，重训在相同开发受试者上重新拟合。")


def temporal(d):
    q=read(d,"temporal","windows").query("group=='all'")
    s=read(d,"temporal","scales").set_index(["bank","group"])
    tags=["g0.1_specific","g0.1_coherent","g0.1_combo"]
    f=sheet(6.3,"旧 EEGNet 的时间归因与整段标准化都受末窗影响",
            "闭眼留出集第一折，99 人、107 个访次，0.1 rad。左图读取已存归因，右图在输入波形上只改变求标准差使用的时间范围。","04b   /   旧时序归因")
    g=f.add_gridspec(1,2,top=.685,bottom=.205,left=.09,right=.952,wspace=.29,width_ratios=[1.38,1])
    ax=f.add_subplot(g[0,0]);cx=f.add_subplot(g[0,1])
    pairs=[("S",BLUE,"o"),("C",MDD,"D"),("S+C",CTL,"s")]
    legend(f,pairs,.807,x=.081)
    for i,(key,(name,c,m)) in enumerate(zip(tags,pairs)):
        values=q[q.condition==key].sort_values("start")
        y=values.relative.to_numpy()*100
        require(len(values)==30 and np.isclose(y.sum(),100),"Time alignment changed")
        ax.plot(values.start+2,y,color=c,linewidth=1.5,marker=m,markersize=3)
        ax.text(120,y[-1],f"{y[-1]:.1f}%",va="center",fontsize=9.8,color=c,weight="bold")
    ax.axvline(116,lw=.8,c=SOFT,ls="--");ax.set_xlim(0,134);ax.set_ylim(0,26)
    ax.set_xticks([0,20,40,60,80,100,116])
    ax.set_ylabel("平均绝对归因占比（%）");ax.set_xlabel("4 秒窗，点位于窗中心（秒）")
    ax.set_title("每人先求各窗占整段绝对 SHAP 的比例",loc="left")
    tidy(ax)
    groups=[("早组对照",MDD,"o"),("晚组对照",BLUE,"D"),("MDD",CTL,"s")]
    legend(f,groups,.807,x=.627)
    for i,key in enumerate(["raw",*tags[:2]]):
        for j,group in enumerate(("early_control","late_control","mdd")):
            z=s.loc[key,group]
            y=i+(j-1)*.26
            cx.plot([z.ratio_q25,z.ratio_q75],[y,y],c=groups[j][1],lw=2.2)
            cx.plot(z.median_ratio,y,groups[j][2],ms=6.6,c=groups[j][1],mec="white",mew=.65)
    cx.set_yticks(range(3),["Raw","S","C"]);cx.set_ylim(2.5,-.5);cx.set_xlim(-.012,1.02)
    cx.set_xticks(np.linspace(0,1,6));tidy(cx,"x")
    cx.set_xlabel("前 116 秒 SD  /  全段 SD")
    cx.set_title("整段标准化后，早段相对波动幅度",loc="left")
    save(f,d,"04b_temporal","右图按人取各导中位数，点为人群中位数，线为四分位范围。早、晚组对照各 6、30 人，MDD 为 63 人。图示第一折存档，不能代表其余九折或睁眼记录。")


def technical(d):
    root="technical_groups"
    a=read(d,root,"metrics").query("subset=='all'").set_index("partition")
    cols=["Control","MDD","Non-MDD"]
    technical=read(d,root,"technical_composition").set_index("group").loc[
        ["late_edf","early_edf","bdf"],cols].to_numpy()
    prior=read(d,root,"historical_composition").set_index("cluster").loc[
        ["cluster_2","cluster_0","cluster_1"],cols].to_numpy()
    require(np.array_equal(technical.sum(0),prior.sum(0)) and prior.sum()==1040,"Different participants")
    f=sheet(5.65,"仅按文件格式与末端突变时刻分组，就能复现大部分目录标签",
            "两张表使用同一批 1,040 人。数字为人数，底色表示每列中落在该行的比例。左图没有使用功率、连接性或诊断字段来分组。","10   /   技术对照")
    g=f.add_gridspec(1,2,left=.135,right=.953,top=.647,bottom=.267,wspace=.39)
    for col,(v,row,name,metric,color) in enumerate([
        (technical,["较晚 EDF","较早 EDF","BDF"],"格式与时序规则","group",CTL),
        (prior,["原簇 2","原簇 0","原簇 1"],"历史 0.02 rad 相干支连接性谱聚类","0.02_coherent_conn",BLUE)]):
        ax=f.add_subplot(g[0,col])
        u=v/v.sum(0)
        cm=mpl.colors.LinearSegmentedColormap.from_list("counts",[LIGHT,color])
        ax.imshow(u,vmin=0,vmax=1,cmap=cm,aspect="auto")
        for j,i in np.ndindex(v.shape):
            ax.text(i,j,str(v[j,i]),ha="center",va="center",color="white" if u[j,i]>.56 else INK,
                weight="bold" if u[j,i]>.5 else "normal",fontsize=14)
        ax.set_xticks(range(3),["对照  174","MDD  314","其他组  552"])
        ax.set_yticks(range(3),row)
        for b in (.5,1.5):
            ax.axhline(b,c="white",lw=2.3);ax.axvline(b,c="white",lw=2.3)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_title(name,loc="left")
        ax.text(0,-.285,"与原分组的调整兰德指数   %.3f"%a.loc[metric,"ari"],color=color,ha="left",
                transform=ax.transAxes,fontsize=11,weight="bold")
    save(f,d,"10_groups","出现相似的列分布不代表同一个人必然落在对应行，也不能据此推断网络或聚类算法直接读取了文件元数据。其他组为原 Non-MDD 目录。")


def controls(d):
    m=read(d,"controls","metrics")
    p=m.query("split=='test' and trained==observed").set_index(["profile","trained"])
    a=read(d,"controls","contrasts").query("mode=='fixed' and split=='test'")
    b=read(d,"controls","shifts").query("split=='test' and left=='coarse' and right=='fine'")
    require(len(p)==10 and (p.n==98).all() and b.shape[0]==2,"Incomplete masked controls")
    f=sheet(8.9,"同一段早期 EEG，仅改变相干分量的量化精度",
        "闭眼前 96 秒，0.02 rad。上图按输入重训并对 98 人评估。下图固定旧分量上训练的模型，对每人更改同一波形的舍入步长。","09   /   量化干预")
    colors=[("default",CTL,"o",-.14),("historical",BLUE,"D",.14)]
    legend(f,[("默认参数  100 轮",CTL,"o"),("历史参数  300 轮",BLUE,"D")],.847,x=.17)
    f.text(.949,.83,"共同的 12,663 个 4 秒窗，五折模型取平均",ha="right",color=SOFT,fontsize=9.8)
    g=f.add_gridspec(1,2,left=.17,right=.95,top=.77,bottom=.494,wspace=.17)
    labels=["Raw","C · 旧分量 EDF","C · 浮点","C · 早段量程","C · 统一 0.060 µV"]
    for i,(key,title) in enumerate([("auc","全部受试者的诊断 AUROC"),("ctrl_auc","只看健康对照，用同一分数区分早晚组")]):
        ax=f.add_subplot(g[0,i])
        panel(ax,5,(.23,1.04),labels if i==0 else [])
        require(p[key+"_lo"].min()>=.23,"Clipped AUROC interval")
        ax.set_title(title,loc="left")
        ax.axvline(.5,color=SOFT,lw=.9,ls="--")
        ax.set_xticks([.3,.4,.5,.6,.7,.8,.9,1.])
        for k,arm in enumerate(["raw","archived","float","early","middle"]):
            for prof,c,mk,s in colors:
                intervals(ax,k+s,p.loc[prof,arm],key,c,mk)
    g=f.add_gridspec(1,2,left=.17,right=.95,top=.38,bottom=.123,wspace=.4)
    ax=f.add_subplot(g[0,0])
    ax.set_title("粗化后，MDD 输出的平均变化",loc="left")
    sets=[("middle","fine"),("coarse","fine"),("coarse","middle"),("archived","centered")]
    panel(ax,len(sets),(-.025,.258),["0.015 → 0.060","0.015 → 0.120","0.060 → 0.120","只改网格起点"])
    ax.set_xticks([0,.05,.10,.15,.20,.25])
    ax.set_xlabel("前三行单位为 µV，横轴为概率差")
    a=a.set_index(["profile","left","right"])
    for k,pair in enumerate(sets):
        for prof,c,mk,s in colors:
            intervals(ax,k+s,a.loc[prof,*pair],"delta_p",c,mk)
    ax=f.add_subplot(g[0,1])
    ax.set_title("0.120 减 0.015 的有符号归因差",loc="left")
    panel(ax,4,(-.048,.99),["相干性","频带功率","PLV","活动度"])
    ax.set_xticks([0,.2,.4,.6,.8])
    ax.set_xlabel("平均 SHAP 变化，单位为对数几率")
    b=b.set_index("profile")
    for k,key in enumerate(["coh","all_power","plv","activity"]):
        for prof,c,mk,s in colors:
            intervals(ax,k+s,b.loc[prof],key,c,mk)
    save(f,d,"09_resolution","横线为按人重采样的 95% 区间。健康对照仅早组 6 人、晚组 29 人。右下方仅列部分特征，单列归因随模型改变，不能直接换算为生理信息。")


def legacy(d):
    a=read(d,"arch_summary","contrasts").query(
        "mode=='refit' and split=='test' and condition==second and left=='prefix' and right=='suffix'")
    b=read(d,"arch_summary","shares").query("phase=='g0.1' and band=='alpha'")
    require(len(a)==26 and a.delta_auc_lo.min()>-.4 and a.delta_auc_hi.max()<.1 and len(b)==8,
            "Missing or clipped legacy comparisons")
    f=sheet(9.75,"等长的 108 秒，留下哪一端影响很大",
       "上图为前 108 秒减后 108 秒的留出 AUROC，负值表示去掉末端后下降。各条件独立重训。下图比较 α 相干功率占比的组间差。","07   /   旧分块重算")
    a=a.set_index(["state","condition"])
    g=f.add_gridspec(1,2,top=.813,bottom=.404,left=.17,right=.951,wspace=.16)
    tags=["raw"]+[p+"_"+k for p in ("g0.02","g0.05","g0.1","g1") for k in ("specific","coherent","combo")]
    labels=["Raw"]+["%s  ·  %s"%(p,k) for p in ("0.02","0.05","0.1","1.0") for k in ("S","C","S+C")]
    legend(f,[("Raw",SOFT,"s"),("特异支 S",BLUE,"o"),("相干支 C",MDD,"D"),("特征联合 S+C",CTL,"o")],.873,x=.17)
    f.text(.949,.857,"横线为逐项配对 95% 区间",ha="right",color=SOFT,fontsize=9.8)
    for i,s in enumerate(("ec","eo")):
        ax=f.add_subplot(g[0,i])
        panel(ax,len(tags),(-.405,.11),labels if i==0 else [])
        ax.set_xticks([-.4,-.3,-.2,-.1,0,.1])
        ax.set_title(EYES[s]+"　·　"+("99 人" if i==0 else "98 人"),loc="left")
        for j,k in enumerate(tags):
            c,mk=(SOFT,"s") if j==0 else [(BLUE,"o"),(MDD,"D"),(CTL,"o")][(j-1)%3]
            intervals(ax,j,a.loc[s,k],"delta_auc",c,mk)
        for j in (.5,3.5,6.5,9.5):
            ax.axhline(j,color=GRID,lw=.8)
    g=f.add_gridspec(1,2,top=.293,bottom=.108,left=.17,right=.951,wspace=.16)
    b=b.set_index(["state","arm"])
    for i,s in enumerate(("ec","eo")):
        ax=f.add_subplot(g[0,i])
        panel(ax,4,(-29,5.9),["全长 120 秒","后 108 秒","前 108 秒","同长扣模板"] if i==0 else [])
        ax.set_xticks([-25,-20,-15,-10,-5,0,5])
        ax.set_title(EYES[s]+"　·　0.1 rad  对照减 MDD（百分点）",loc="left")
        for j,key in enumerate(["full","suffix","prefix","remove"]):
            row=b.loc[s,key]
            color=MDD if j<2 else CTL
            t={k:row[k]*100 for k in ("gap","gap_lo","gap_hi")}
            intervals(ax,j,t,"gap",color)
            x=t["gap_hi"]+.75 if j<2 else t["gap_lo"]-.75
            ax.text(x,j,"%+.2f"%t["gap"],ha="left" if j<2 else "right",va="center",color=color,weight="bold",fontsize=9.8)
    save(f,d,"07_legacy","上图按原十折与受试者留出划分。下图按各状态全队列等权计算。两项均从源 EDF 重算，未复用量化后的分量 EDF。多重比较与同人敏感性见正文。")


def delay(d):
    m=read(d,"dose","metrics").query("condition=='g0.1_combo'").set_index(["state","tag"])
    a=read(d,"dose","power").query("band=='alpha'").set_index(["state","tag"])
    v=read(d,"dose","signal").set_index(["state","tag"])
    lags=[16,80,160,320,450,578]
    f=sheet(5.3,"只移动同一个结束跳变，联合模型的判定随之改变",
         "沿用按旧 12 秒分块重建的全长模型。每个人的背景、各导联响应幅度和输入长度在六次模拟中保持一致。","07b   /   同人时序干预")
    g=f.add_gridspec(1,3,top=.635,bottom=.224,left=.083,right=.951,wspace=.31)
    cols=[("末 4 秒绝对峰值中位数","mV",(0,7.4)),("S+C 的 MDD 平均输出","0 – 1",(0,1.03)),
          ("平均 α 相干功率占比","%",(25,61))]
    settings=[("ec",CTL,"o"),("eo",MDD,"D")]
    legend(f,[("EC   99 人",CTL,"o"),("EO   98 人",MDD,"D")],.794,x=.077)
    f.text(.949,.768,"横轴为模拟归零时刻相对 120 秒截点的延迟（毫秒）",color=SOFT,fontsize=10,ha="right")
    for i,(title,unit,bounds) in enumerate(cols):
        ax=f.add_subplot(g[0,i]);ax.set_title(title+"    "+unit,loc="left")
        for s,c,mk in settings:
            idx=[(s,"ms"+str(n)) for n in lags]
            q=m.loc[idx]
            y=[v.loc[idx,"median_peak_uv"]/1e3,q.probability,a.loc[idx,"mean"]*100][i]
            if i==1:
                ax.fill_between(lags,q.probability_lo.values,q.probability_hi.values,color=c,alpha=.12,lw=0)
            ax.plot(lags,y,marker=mk,ms=5.9,color=c,lw=1.8,mec="white",mew=.6,ls="-" if s=="ec" else "--")
        ax.set_ylim(*bounds)
        ax.set_xlim(-10,606)
        ax.set_xticks(lags)
        tidy(ax)
    save(f,d,"07b_delay","中图阴影为逐时刻 95% 配对重采样区间。左图的两条曲线几乎重叠。连线仅用于读图，六个离散时刻以外没有施加干预。")


def grid(d):
    z=read(d,"independent","contrasts").query("split=='test' and right=='precision'")
    require(len(z)==48 and np.isfinite(z.delta_auc_lo).all() and np.isfinite(z.delta_auc_hi).all(),
            "Missing voltage grid comparisons")
    # Identical scales for the two panels. Leave room for the interval endpoints.
    left=min(-.1,np.floor((z.delta_auc_lo.min()-.012)*10)*.1)
    right=max(.1,np.ceil((z.delta_auc_hi.max()+.012)*10)*.1)
    z=z.set_index(["state","condition","left"])
    f=sheet(7.55,"只取前 96 秒，比较两种量化方式与保留浮点的差异",
        "同一批人、同一段波形、相同相位和十折划分。仅更改表示分量的电压网格，分别重训默认 XGBoost。","08   /   整段量程的影响")
    g=f.add_gridspec(1,2,top=.75,bottom=.165,left=.153,right=.948,wspace=.14)
    tags=[p+"_"+k for p in ("g0.02","g0.05","g0.1","g1") for k in ("specific","coherent","combo")]
    labels=["%s  ·  %s"%(p,k) for p in ("0.02","0.05","0.1","1.0") for k in ("S","C","S+C")]
    legend(f,[("沿用旧全长 EDF 量程",MDD,"D"),("仅按前 96 秒定标",BLUE,"o")],.84,x=.145)
    f.text(.948,.821,"横线为逐项配对 95% 区间",ha="right",color=SOFT,fontsize=10)
    for i,s in enumerate(("ec","eo")):
        ax=f.add_subplot(g[0,i])
        panel(ax,12,(left,right),labels if i==0 else [])
        ax.set_title(EYES[s]+"　·　"+("99 人" if i==0 else "98 人"),loc="left")
        for j,k in enumerate(tags):
            for y,bank,c,marker in ((-.16,"export_grid",MDD,"D"),(.16,"early_grid",BLUE,"o")):
                intervals(ax,j+y,z.loc[s,k,bank],"delta_auc",c,marker)
        for j in (2.5,5.5,8.5):
            ax.axhline(j,color=GRID,lw=.9)
        ax.set_xticks(np.arange(left,right+.01,.05))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel("留出 AUROC 之差   ·   舍入后减浮点")
    save(f,d,"08_grid","正值表示舍入后的诊断区分度较高。S 为特异支，C 为相干支。浮点以已量化的源 EDF 为起点。按受试者重采样，未作跨相位多重校正。")


def factorial(d):
    q=read(d,"crossed","effects").query("split=='test'")
    require(len(q)==20 and (q.n==98).all(),"Invalid 4 s contrast count")
    f=sheet(7.25,"同一批 4 秒窗，把结束响应和舍入精度分开检验",
        "固定 529 条记录的 15,314 个入选窗。只比较 0.02 rad 相干支。上行在每个条件重训，下行固定原响应、旧量程的模型。","09b   /   五折复算")
    effects=["timing_at_grid","timing_float","grid_with_timing","grid_without_timing","joint"]
    labels=["末端效应  ·  旧量程","末端效应  ·  浮点","舍入效应  ·  原响应",
            "舍入效应  ·  扣模板","两项一起改变"]
    legend(f,[("保留响应 减 扣模板",BLUE,"o"),("旧量程 减 浮点",MDD,"D"),("原响应且旧量程 减 扣模板且浮点",CTL,"s")],
           .834,x=.19)
    panels=f.add_gridspec(2,2,left=.195,right=.95,top=.737,bottom=.16,wspace=.13,hspace=.43)
    a=q.set_index(["mode","profile","effect"])
    left=min(-.10,np.floor((q.delta_auc_lo.min()-.01)*20)/20)
    right=max(.10,np.ceil((q.delta_auc_hi.max()+.01)*20)/20)
    for j,(profile,name) in enumerate((("historical","历史参数"),("default","默认参数"))):
        for i,(mode,t) in enumerate((("refit","分别重训"),("frozen","冻结模型"))):
            ax=f.add_subplot(panels[i,j])
            ax.set_title(name+"　·　"+t,loc="left")
            panel(ax,5,(left,right),labels if j==0 else [])
            marks=np.arange(np.ceil(left*10),np.floor(right*10)+1)*.1
            ax.set_xticks(marks);ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            if i:ax.set_xlabel("ΔAUROC    ·    留出 98 人")
            for k,e in enumerate(effects):
                c,m=[(BLUE,"o"),(BLUE,"o"),(MDD,"D"),(MDD,"D"),(CTL,"s")][k]
                intervals(ax,k,a.loc[mode,profile,e],"delta_auc",c,m)
    save(f,d,"09b_factorial","正值表示第一种条件下的排序能力较高。横线为按人配对重采样的逐项 95% 区间。两类效应可以相互影响，各行不宜直接相加。")


STAGES={"paired":paired,"temporal":temporal,"technical":technical,"controls":controls,"legacy":legacy,"delay":delay,"grid":grid,"factorial":factorial}


def main():
    p=parser()
    p.add_argument("--stages",choices=list(STAGES),nargs="+",default=list(STAGES))
    args=p.parse_args()
    style()
    for tag in args.stages:
        STAGES[tag](args.out)


if __name__=="__main__":
    main()
