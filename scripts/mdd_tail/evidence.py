"""Compact, auditable aggregate tables for the forensic report. No model fitting."""
from __future__ import annotations
from pathlib import Path
import json
import zipfile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scripts.icunet_pair.protocol import CH,require,sha,as_json,order_check
from scripts.icunet_pair.study import write_tables
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.statistics import est
from .historical import source
from .legacy_wave import PHASES
from .cohort import Cohort
from .inventory import parser


def quant(d,h):
    z=pd.Series(d).dropna().astype(float)
    return {h+"_"+k:v for k,v in zip(["n","min","q05","q25","median","q75","q95","max"],
        [len(z),*z.quantile([0,.05,.25,.50,.75,.95,1]).tolist()],strict=True)}


def groups(r):
    yield dict(state="combined",diagnosis="all"),r
    for name,t in r.groupby("state"):
        yield dict(state=name,diagnosis="all"),t
        for k,a in t.groupby("diagnosis"):
            yield dict(state=name,diagnosis=k),a


def windows(r,events,ch):
    peak=[];fits=[];marginal=[];by_length=[];sites=[]
    for code,t in groups(r):
        fixed=dict(**code,n=len(t),people=t.pid.nunique())
        e=t[t.strong]
        fields=["core_score","explained_before","iir2_before","iir6_before","fir_before","jump_s",
                "explained_cut","explained_eof4","maxdc_uv","median_absdc_uv","uv_per_count","early_max_uv",
                "cut_after_uv","eof_after_uv","pen_after_uv","onset_model_s","step_s","n_same_sign"]
        fits.append(dict(**fixed,strong=len(e),strong_hit=(e.cut_max_uv>200).sum(),
            clean_after=int((e.cut_after_uv<=200).sum()),residual_gt200=int((t.cut_after_uv>200).sum()),
            early_gt200=int((t.early_max_uv>200).sum()),early_gt1000=int((t.early_max_uv>1000).sum()),
            mixed_sign=int((e.n_same_sign<22).sum()),earlier=(t.jump_s<120.1).sum(),
            internal_rail=(t.internal_saturations>0).sum(),**{k:v for f in fields for k,v in quant(t[f],f).items()}))
        for nm in ("start","pre","pen","cut","eof","extra"):
            part=t[t[nm+"_max_uv"].notna()]
            tab=[f for f in ("max_uv","peak_s","first_s","first11_s","duration11_s","duration_any_s","affected",
                    "simultaneous","over1k","power_frac") if nm+"_"+f in t]
            pk=part[nm+"_max_uv"]
            item=dict(**code,window=nm,n=len(part),people=part.pid.nunique(),gt200=(pk>200).sum(),
                    gt1000=(pk>1000).sum(),gt5000=(pk>5000).sum(),at_least_half=(part[nm+"_simultaneous"]>=11).sum(),
                    all22=(part[nm+"_simultaneous"]==22).sum(),
                    **{k:v for f in tab for k,v in quant(part[nm+"_"+f],f).items()})
            if nm in ("cut","eof"):
                start=events.loc[part.index,nm+"_broad20_first_s"]
                item.update(quant(start,"first11_20ms"))
            peak.append(item)
        for length,part in t.groupby("seconds"):
            by_length.append(dict(**code,seconds=length,n=len(part),people=part.pid.nunique(),
                cut=(part.cut_max_uv>200).sum(),eof=(part.eof_max_uv>200).sum(),strong=part.strong.sum(),
                median_cut=part.cut_max_uv.median(),median_eof=part.eof_max_uv.median(),
                jump=part.jump_s.median(),step=part.step_s.median()))
        sub=ch[ch.id.isin(t.id)]
        for c,part in sub.groupby("channel"):
            row=dict(**code,channel=c,role=part.role.iloc[0],n=len(part),
                 jump_count=(t.jump_ch==c).sum(),median_q=part.explained_eof.median())
            for tag in ("cut","eof"):
                vals=abs(part[tag+"_uv"])
                row.update({tag+"_any":(vals>200).sum(),tag+"_over1k":(vals>1000).sum(),
                    tag+"_leads":(t[tag+"_peak_ch"]==c).sum() if c in CH else np.nan,
                    tag+"_median":vals.median(),tag+"_p95":vals.quantile(.95),
                    tag+"_peak_time":part[tag+"_peak_s"].median(),
                    tag+"_first":part[tag+"_first_s"].median()})
            marginal.append(row)
        valid=sub[sub.id.isin(e.id)].merge(e[["id","jump_s"]],on="id",validate="many_to_one")
        for role,s in valid.groupby("role"):
            dt=abs(s.max_slope_s-s.jump_s)
            sites.append(dict(**code,region=role,n=len(s),within_8ms=(dt<=.0080001).sum(),
                              median_q=s.explained_eof.median(),within_4ms=(dt<=.0040001).sum()))
    return dict(windows=peak,fit=fits,leads=marginal,synchrony=sites,by_length=by_length)


def crop(r,data):
    times=[];stats=[];trials=[]
    p=data["peak100ms"].max(1)
    original=data["epoch_max"]
    for i in range(30):
        for code,z in groups(r):
            u=original[z.index,i]
            times.append(dict(**code,start=4*i,stop=4*i+4,n=len(u),nonzero=(u>0).sum(),
                         high=(u>200).sum(),gt1k=(u>1000).sum(),median=np.median(u),p90=np.quantile(u,.9)))
    for s in ("ec","eo"):
        pop=Cohort(r,s,"all")
        paired=Cohort(r[r.paired],s,"test")
        for k in range(41):
            v=p[:,k:k+40].max(1)
            # No tuning. Larger voltage is taken as the MDD direction at each cutoff, even when reversed.
            combined=pop.avg(v[pop.index])
            test=paired.avg(v[paired.index])
            yy=pop.y
            stats.append(dict(state=s,end=116+k*.1,raw_auc=roc_auc_score(yy,combined),
                test_auc=roc_auc_score(paired.y,test),n=pop.n,control=np.median(combined[yy==0]),
                mdd=np.median(combined[yy==1]),positive=(v[pop.index]>200).sum()))
        for loc,name in (("pen_max_uv","112_116"),("cut_max_uv","116_120"),("eof_max_uv","end_4"),
                  ("cut_after_uv","subtracted"),("early_max_uv","0_100"),("jump_s","jump")):
            v=pop.avg(r.loc[pop.index,loc].to_numpy())
            if loc=="jump_s":v=-v
            auc,rep=pop.boot.auc(v)
            trials.append(dict(state=s,n=pop.n,window=name,**est("auc",auc,rep)))
    require((original[r.paired]>200).sum()==3464 and (original[r.paired,-1]>200).sum()==1048 and
             (original[r.paired,-2]>200).sum()==82,"Recheck of previous paired counts failed")
    return dict(epoch_grid=times,cutoff=stats,untrained=trials)


def references(d,r):
    target=d/"private"
    table=lambda k:pd.read_csv(target/(k+".csv"))
    get=lambda k:json.loads((d/(k+".json")).read_text())
    for k,f,a in [("bdf","bdf_controls","sha"),("calibration","calibration","sha"),
                ("auxiliary","auxiliary","test"),("auxiliary","aux_coverage","coverage"),
                ("cessation","cessation","data")]:
        require(sha(target/(f+".csv"))==get(k)[a],"Unverified controls")
    b=table("bdf_controls")
    c=table("calibration")
    require(len(b)==601 and np.array_equal(c.id,b.id) and not set(b.pid)&set(r.pid),"Non-independent group")
    u=b[b.plateau>0];v=c[c.plateau>0]
    require(len(u)==598 and (u.pred_lag_error==0).all() and (v.full_fit==22).all(),"BDF timing drift")
    summary=dict(n=len(u),people=u.pid.nunique(),n_all=len(b),people_all=b.pid.nunique(),
        known=int((u.pred_lag_error==0).sum()),strict=int(u.strict32.sum()),unchanged=int((u.repeats_elsewhere==0).sum()),
        common32=int((u.exact_common==32).sum()),truth=int(u.strong.sum()),
        true_negative=int((~b[b.plateau==0].strong).sum()),cut_n=int(u.retain_cut_uv.count()),
        native_zero_high=int((u.max_retained_uv>200).sum()),extend_high=int((u.max_held_uv>200).sum()),
        crop_high=int((u.max_cropped_uv>200).sum()),retained_cut_high=int((u.retain_cut_uv>200).sum()),
        held_cut_high=int((u.hold_cut_uv>200).sum()),fit_full=int(v.full_fit.sum()),fit_truncated=int(v.before_fit.sum()),
        digital_rail=int(v.n_clipped.sum()),n_extreme=int(v.n_extreme.sum()),codes_far=int(v.far.sum()),
        statuses=int(b.status_distinct.max()),delta_status=int(sum(((b[tag+"_before"]>200)!=(b[tag+"_after"]>200)).sum()
                     for tag in ("retain","hold"))),roundtrips=len(b)*2,
        error_max=float(b[["retain_export_error_uv","hold_export_error_uv"]].max().max()),
        ratio_max=float(b[["retain_export_ratio","hold_export_ratio"]].max().max()),
        matching_grid=int(r[r.strong].lag_500.isin(u.plateau).sum()))
    for k in ("native_jump_uv","native_pre_slope_uv","max_retained_uv","max_held_uv","max_cropped_uv",
              "score_delta","dcrms_rel","true_step_s","plateau","max_term_delta","end_main_uv"):
        summary[k]=float(u[k].median())
    controls=[]
    for name in [k for k in c if k.startswith(("until","atleast","first"))]:
        z=v[name].dropna()
        controls.append(dict(field=name,n=len(z),median=z.median(),p95=z.quantile(.95),p99=z.quantile(.99),
               maximum=z.max(),gt1=(z>1).sum(),gt10=(z>10).sum(),gt50=(z>50).sum(),gt200=(z>200).sum()))
    f=table("cessation")
    out=[]
    for k,a in f.groupby("group"):
        z=a[a.eligible]
        out.append(dict(group=k,n=len(a),eligible=len(z),decline=(z.ratio<.1).sum(),
                   **{key:value for v in ["before_uv","after_uv","ratio","post_norm"]
                     for key,value in quant(z[v],v).items()}))
    au=table("auxiliary")
    results=[]
    for k,t in [("EC",au[au.group=="target"]),("EC_confirm",au[(au.group=="target")&(~au.discovery)]),
                ("control_plateau",au[au.actual>0]),("control_absent",au[au.actual==0])]:
        g=t[t.eligible]
        j=g.lag_500 if k.startswith("EC") else g.actual
        results.append(dict(sample=k,n=len(t),usable=len(g),exact=int((j==g.lag).sum()),
             supported=int(g.aux_supported.sum()),enough=g.post_q.count(),post_gt99=(g.post_q>.99).sum(),
             **{key:value for v in ("core","pre_abs_uv","post_abs_uv","residual_mean_uv","offset_corr",
                 "rel_pre_error","post_relative","post_q","edge_q","prediction_rms_uv","precision_rms_uv")
                         for key,value in quant(g[v],v).items()}))
    rows=[]
    for label,vals in [("BDF_control",u.plateau),("EC",r[r.state.eq("ec")&r.strong].lag_500),
                       ("EO",r[r.state.eq("eo")&r.strong].lag_500)]:
        for tick,num in vals.value_counts().sort_index().items():
            rows.append(dict(group=label,lag=int(tick),n=int(num),total=len(vals)))
    return dict(controls=[summary],spread=controls,cessation=out,auxiliary=results,lag_histogram=rows)


def archive(d):
    t=d/"private"
    u=pd.read_csv(t/"archive.csv")
    m=pd.read_csv(t/"flat_classified.csv")
    out=[]
    for (state,phase),g in u.groupby(["state","phase"]):
        common=g.phase.iloc[0] in PHASES
        v=m[m.phase.eq(phase)&m.state.eq(state)]
        info=dict(state=state,phase=phase,primary=common,n=len(g),people=g.pid.nunique(),
                   records_touched=g.loc[g.coh_valid<g.coh_total,"id"].nunique(),
                   unstable_people=g.loc[g.unstable>0,"pid"].nunique(),
                   mne_max=g.mne_max_error.max(),bound_max=g.ratio_reconstruction.max())
        for key in ["expected_groups","groups","processed","below","unstable","failed","missing","closed",
                    "nonfinite","phase_zero","spec_valid","spec_total","coh_valid","coh_total",
                    "coh_flat_constant","coh_flat_zero","coh_whole_flat"]:
            info[key]=g[key].sum()
        for bank in ["raw","spec","coh"]:
            info[bank+"_cut_gt200"]=(g[bank+"_cut_peak"]>200).sum()
            info[bank+"_cut_median"]=g[bank+"_cut_peak"].median()
        for why in ("quantized","numerical","gated"):
            info[why]=(v.reason==why).sum() if common else np.nan
        if common:
            require(len(v)==info["coh_total"]-info["coh_valid"],"Unresolved archive provenance")
        out.append(info)
    return dict(archive=out)


def run(args):
    ensure_cpu()
    r=source(args)
    d=args.out;private=d/"private"
    seal=json.loads((d/"localization/events.json").read_text())
    require(sha(private/"events.csv")==seal["events"],"Changed threshold crossing table")
    ev=pd.read_csv(private/"events.csv");ch=pd.read_csv(private/"channels.csv")
    require(np.array_equal(r.id,ev.id),"Mismatched segments")
    tables=windows(r,ev,ch)
    with np.load(private/"localization.npz",allow_pickle=False) as a:
        order_check(a["ch"])
        require(np.array_equal(a["ids"],r.id),"Mismatched localization")
        tables.update(crop(r,a))
    tables.update(references(d,r));tables.update(archive(d))
    dest=d/"evidence"
    write_tables(dest,tables)
    as_json(dest/"receipt.json",dict(code=sha(__file__),records=len(r),channels=len(ch),
        source={f:sha(d/f) for f in ("preflight.json","localization.json","localization/events.json",
               "calibration.json","bdf.json","cessation.json","auxiliary.json","archive.json","replay.json")},
        hashes={p.name:sha(p) for p in dest.glob("*.csv")}))
    print("VERIFIED",len(tables),len(r))
    print(pd.DataFrame(tables["controls"]).T.to_string(header=False))


if __name__=="__main__":
    run(parser().parse_args())
