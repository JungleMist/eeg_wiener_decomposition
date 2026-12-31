"""Read-only recovery of time-resolved Gradient SHAP from the surviving EC fold.

No checkpoint deserialization, fitting or model execution. Reconstruct the old
signal scales using only validated, stable holdout inputs. Keep the distinction
between single-fold historical SHAP and our ten-fold XGBoost results.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import json
import subprocess

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from scripts.icunet_pair.protocol import CH,sha,as_json,require,order_check,group_check
from scripts.icunet_pair.statistics import reduce_mean,Bootstrap
from scripts.icunet_pair.study import write_tables
from . import native,archive
from .conditional import check,wins
from .historical import source
from .inventory import parser,checked_files


def originals(cfg):
    source_root=Path(__file__).resolve().parents[2]
    revision=subprocess.check_output(["git","rev-parse","e0b2bf1^{commit}"],cwd=source_root,text=True).strip()
    expected={"scripts/run_mdd_ec_cv.py","scripts/ECMAD.py","eeg_bg/features/connectivity.py"}
    require(set(cfg["code_sha256"])==expected,"Unknown original sources")
    for f in sorted(expected):
        data=subprocess.check_output(["git","show",revision+":"+f],cwd=source_root)
        require(sha256(data).hexdigest()==cfg["code_sha256"][f],"Different historical pipeline")
    return revision


def names(arm):
    return list(CH) if not arm.endswith("_combo") else [
        name+":"+ch for name in ("specific","coherent") for ch in CH]


def inventory(args):
    require(not args.server,"Use local read-only archives")
    root=args.out.parent/"mdd_ec_cv"
    r=source(args)
    manifest,_=checked_files(args)
    old=check(args.out/"history")
    fn=root/"run_config.json"
    cfg=json.loads(fn.read_text())
    order_check(cfg["channels"])
    require((cfg["edf_sfreq"],cfg["model_sfreq"],cfg["epoch_seconds"])==(250,125,120) and
            sha(fn)==old["inputs"]["mdd_ec_cv/run_config.json"] and group_check()["resolved"]==4,
            "Mismatched data or channel specification")
    v=r[(r.state=="ec")&(r.fold==0)].copy()
    v["path"]=manifest.set_index("id").loc[v.id,"path"].to_numpy()
    rec=pd.read_csv(root/"recordings.csv")
    fold=pd.read_csv(root/"splits.csv").query("fold==1")
    all_rows=rec.merge(fold,on=["participant_id","label"],validate="many_to_one")
    rows=all_rows[all_rows.split=="test"]
    test=v.merge(rows,how="inner",left_on=["pid","session","diagnosis"],
                 right_on=["participant_id","session","label"],validate="one_to_one")
    require(len(test)==len(rows)==107 and test.pid.nunique()==99 and len(all_rows)==534 and
            test.recording_id.is_unique and test.strong.all(),"Unpaired held-out set")
    hist=pd.read_csv(args.out/"private/archive.csv")
    archive_rows=hist[(hist.state=="ec")&(hist.fold==0)&hist.phase.isin(["g0.02","g0.05","g0.1"])]
    require(len(archive_rows)==321 and archive_rows.groups.sum()==321*40 and
            archive_rows.pre_gate.eq(22).all() and archive_rows.model_channels.eq(22).all() and
            archive_rows.present.eq(32).all() and archive_rows.unstable.sum()==0 and
            not archive_rows[["failed","missing","nonfinite","raw_whole_flat","spec_whole_flat",
                              "coh_whole_flat"]].to_numpy().any(),"Incomplete test waveforms")
    fc=pd.read_csv(args.out/"private/flat_classified.csv")
    f=fc[fc.id.isin(test.id)&fc.phase.isin(archive_rows.phase.unique())]
    require(f.reason.isin(["gated","quantized"]).all() and
            len(f)==(archive_rows.coh_total-archive_rows.coh_valid).sum(),"Unexplained channel")
    records=[];stages=[]
    for cond in cfg["conditions"]:
        d=root/"eegnet"/"fold_01"/cond
        file=d/"complete.json"
        tag=dict(condition=cond,fold=1)
        if not file.exists():
            records.append(dict(**tag,status="no_receipt",failed=""))
            continue
        expected=json.loads(file.read_text())
        required={"shap_test.npz","shap_test_epochs.csv","test_predictions.csv","validation_predictions.csv",
                  "metrics.json","shap_background_epochs.csv","shap_channel_importance.csv","best_model.pt"}
        require(required<=set(expected) and all(Path(k).name==k for k in expected),"Incomplete receipt")
        wrong=[k for k,h in expected.items() if not (d/k).is_file() or sha(d/k)!=h]
        records.append(dict(**tag,status="mismatch" if wrong else "ok",failed=" ".join(wrong),receipt=sha(file)))
        if not wrong:
            require(cond.split("_")[0] in set(archive_rows.phase),"New phase needs checks")
            stages.append(cond)
    require(len(stages)==8 and len(records)==13,"Unexpected archive scope")
    return root,test,all_rows,archive_rows,records,stages,old,originals(cfg)


def linkage(root,test,rows,cond,old):
    d=root/"eegnet/fold_01"/cond
    keys=["participant_id","recording_id","label"]
    src=pd.read_csv(d/"shap_test_epochs.csv")
    bg=pd.read_csv(d/"shap_background_epochs.csv")
    require(len(src)==107 and len(bg)==bg.participant_id.nunique()==32 and
        not src.epoch_start_sample.any() and not bg.epoch_start_sample.any() and
        len(bg.merge(rows[rows.split=="train"],on=keys,validate="one_to_one"))==32,
        "Attribution background or foreground mix-up")
    alignment=src.merge(test,on=keys,validate="one_to_one")
    require(len(alignment)==len(test) and np.array_equal(alignment.recording_id,src.recording_id),
            "Wrong order in time-resolved archive")
    oof=root/("summary/eegnet_"+cond+"_validation_oof.csv")
    require(sha(oof)==old["inputs"][str(oof.relative_to(root.parent))],"Changed OOF")
    v=pd.read_csv(oof).query("fold==1").sort_values("participant_id")
    f=pd.read_csv(root/"summary/fold_metrics.csv")
    met=json.loads((d/"metrics.json").read_text())
    delta=[]
    for split in ["validation","test"]:
        a=pd.read_csv(d/(split+"_predictions.csv")).sort_values("participant_id")
        check_rows=rows[rows.split==split].groupby("participant_id").label.agg(["size","first"])
        require(np.array_equal(check_rows.index,a.participant_id) and
                np.array_equal(check_rows["size"],a.n_epochs) and np.array_equal(check_rows["first"],a.true_label)
                and a.pred_proba.between(0,1).all(),"Missing historical output")
        s=f[(f.condition==cond)&(f.method=="eegnet")&(f.fold==1)&(f.split==split)].iloc[0]
        x=a.pred_proba.to_numpy()
        y=a.true_label.eq(1).to_numpy()
        auc=wins(x[y],x[~y]).mean()
        delta.extend([abs(auc-s.auroc),abs(auc-met[split]["auroc"])])
        if split=="validation":
            require(np.array_equal(v.participant_id,a.participant_id) and
                    np.array_equal(v.pred_proba,a.pred_proba),"Different training history")
    require(max(delta)<1.e-10,"Single-fold archive cannot be linked to metrics")
    return alignment,auc


def scale(job):
    """Measure how including the last four seconds changes the normalization denominator."""
    row,provenance=job
    p=Path(row["path"])
    r=native.read(p,state="ec",expect=row["sha"],compare=False)
    native.source_check(r)
    extra=tuple(c for c in r.names if c not in CH)
    require(group_check(r.names,passthrough=extra)["targets"]==22,"Wrong physical set")
    banks={"raw":r}
    for phase,g in provenance.items():
        m,s,c=archive.paths(p,phase,"ec")
        require(sha(m)==g["meta_sha"] and r.sha==g["raw_sha"],"Wrong decomposition reference")
        for label,f,k in [("specific",s,"spec"),("coherent",c,"coh")]:
            x=native.read(f,state="ec",expect=g[k+"_sha"],component=True,compare=False)
            order_check(x.names,r.names)
            require(x.picks==r.picks and x.secs==120,"Inconsistent layout")
            banks[phase+"_"+label]=x
    out={}
    for tag,obj in banks.items():
        native_x=obj.x[:,:30000]
        require(native_x.shape==(22,30000) and np.isfinite(native_x).all(),"Invalid readout")
        v=resample_poly(native_x,1,2,axis=-1).astype(np.float32)
        ok=np.ptp(v.reshape(22,30,500),axis=-1)>0
        require(np.isfinite(v).all() and ok.any(1).all() and
                not ((~ok)&(np.ptp(native_x.reshape(22,30,1000),axis=-1)>0)).any(),
                "Degenerate channel after resampling")
        full=v.std(axis=1)
        early=v[:,:14500].std(axis=1)
        require(early.min()>1.e-6 and full.min()>1.e-6,"Absent channel on tested interval")
        # Ratio of early fluctuations after full-record vs truncated z-normalization.
        ratio=early/full
        energy=(v.astype(float)-v.mean(1)[:,None])**2
        out[tag]=dict(ratio=ratio,flat=~ok,energy=energy[:,-500:].sum(1)/energy.sum(1))
    return out


def collapse(values,codes,n):
    """Collapse least informative axes first. Preserve subjects as the resampling unit."""
    require(values.ndim==3 and values.shape[2]==15000 and np.isfinite(values).all(),"Bad attribution shape")
    time=reduce_mean(np.abs(values).sum(axis=1,dtype=float),codes,n)
    windows=time.reshape(n,30,500).sum(2)
    channel=reduce_mean(np.abs(values[:,:,-500:]).sum(axis=2,dtype=float),codes,n)
    all_channels=reduce_mean(np.abs(values).sum(axis=2,dtype=float),codes,n)
    total=windows.sum(1)
    require(np.all(total>0) and np.allclose(total,all_channels.sum(1)) and
            np.allclose(channel.sum(1),windows[:,-1]),"Inconsistent spatial and temporal sums")
    return time,windows,channel,all_channels


def stats(root,test,all_rows,k,old):
    d=root/"eegnet/fold_01"/k
    a,auc=linkage(root,test,all_rows,k,old)
    people,codes=np.unique(a.pid,return_inverse=True)
    n=len(people)
    persons=a.groupby("pid").first().reindex(people)
    samples=Bootstrap(persons.diagnosis.to_numpy())
    order=names(k)
    with np.load(d/"shap_test.npz",allow_pickle=False) as u:
        order_check(u["names"],order)
        phi=u["values"]
    require(phi.dtype==np.float32 and phi.shape==(107,len(order),15000),"Changed temporal samples")
    time,windows,tail,all_channels=collapse(phi,codes,n)
    old_map=pd.read_csv(d/"shap_channel_importance.csv").set_index("channel").loc[order]
    empirical=reduce_mean(np.abs(phi).mean(-1),codes,n).mean(0)
    error=np.max(abs(empirical-old_map.mean_abs_shap.to_numpy()))
    require(error<1e-10,"Historical SHAP values differ")
    full=windows.sum(1)
    ratio=windows[:,-1]/full
    extra=windows[:,0]/full
    maximum=np.argmax(windows,axis=1)
    last=tail.mean(0)
    if len(order)==44:
        bank=last[22:].sum()/last.sum()
        before=all_channels.mean(0)
        overall=before[22:].sum()/before.sum()
    else:
        bank=overall=np.nan
    top=int(last.argmax())
    fraction=(time.mean(0)/full.mean()).reshape(3000,5).sum(1)
    peak=int(np.argmax(fraction))
    summary=dict(condition=k,n=n,visits=len(a),auc=auc,ranking_error=error,
           tail_pooled=windows[:,-1].sum()/full.sum(),median=np.median(ratio),
           **samples.mean("tail",ratio),**samples.mean("first",extra),**samples.mean("change",ratio-extra),
           one_second=np.mean(time[:,-125:].sum(1)/full),maximum_last=int(sum(maximum==29)),
           peak40_start=peak*.04,peak40_stop=(peak+1)*.04,peak40_mass=fraction[peak],
           top_channel=order[top],top_channel_fraction=last[top]/last.sum(),
           tail_coherent=bank,all_coherent=overall)
    strata=[];blocks=[];spatial=[]
    for label,mask in [("all",np.ones(n,dtype=bool)),("mdd",persons.diagnosis.eq(1).to_numpy()),
       ("early_control",(persons.diagnosis.eq(0)&persons.jump_s.lt(120.1)).to_numpy()),
       ("late_control",(persons.diagnosis.eq(0)&persons.jump_s.ge(120.1)).to_numpy())]:
        require(mask.any(),"Missing clinical bin")
        strata.append(dict(condition=k,group=label,n=mask.sum(),tail=ratio[mask].mean(),
                      first=extra[mask].mean(),maximum_last=(maximum[mask]==29).sum()))
        for j in range(30):
            blocks.append(dict(condition=k,group=label,start=4*j,end=4*j+4,
                          relative=np.mean(windows[mask,j]/full[mask])))
    for j,ch in enumerate(order):
        spatial.append(dict(condition=k,channel=ch,tail=last[j]/last.sum(),
                  total=all_channels[:,j].sum()/all_channels.sum()))
    return summary,strata,blocks,spatial


def run(args):
    root,t,rows,wave,audit,stages,old,revision=inventory(args)
    single={};breakdown=[];temporal=[];topography=[]
    for k in stages:
        item,per,win,by_lead=stats(root,t,rows,k,old)
        single[k]=item;breakdown.extend(per);temporal.extend(win);topography.extend(by_lead)
        print("VERIFIED",k,len(win),flush=True)
    tasks=[(r,wave[wave.id==r["id"]].set_index("phase").to_dict("index")) for r in t.to_dict("records")]
    scales=[];coverage=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        table=list(pool.map(scale,tasks))
    people,code=np.unique(t.pid,return_inverse=True)
    for tag in table[0]:
        ratio=reduce_mean(np.stack([q[tag]["ratio"] for q in table]),code,len(people))
        energy=reduce_mean(np.stack([q[tag]["energy"] for q in table]),code,len(people))
        valid=~np.stack([q[tag]["flat"] for q in table])
        ordered=t.groupby("pid").first().reindex(people)
        for group,mask in [("all",np.ones(99,bool)),("mdd",ordered.diagnosis.eq(1).to_numpy()),
                 ("early_control",(ordered.diagnosis.eq(0)&ordered.jump_s.lt(120.1)).to_numpy()),
                 ("late_control",(ordered.diagnosis.eq(0)&ordered.jump_s.ge(120.1)).to_numpy())]:
            v=np.median(ratio[mask],axis=1)
            scales.append(dict(bank=tag,group=group,n=len(v),median_ratio=np.median(v),mean_ratio=v.mean(),
                       ratio_q25=np.quantile(v,.25),ratio_q75=np.quantile(v,.75),below_half=int(sum(v<.5)),
                       median_energy=np.median(np.median(energy[mask],axis=1))))
        coverage.append(dict(bank=tag,n=len(t),people=len(people),total=valid.size,nonflat=valid.sum(),
                 smallest=valid.sum(1).min(),absent=0,whole_flat=(~valid.any(2)).sum(),
                 **dict(zip(CH,valid.sum((0,2))))))
    out=args.out/"temporal"
    write_tables(out,dict(inventory=audit,attribution=list(single.values()),strata=breakdown,
            windows=temporal,channels=topography,scales=scales,coverage=coverage))
    as_json(out/"receipt.json",dict(code=sha(__file__),history=sha(args.out/"history/receipt.json"),
            fold=1,methods=len(single),audit=sha(args.out/"replay.json"),revision=revision,
            config=sha(root/"run_config.json"),fold_metrics=sha(root/"summary/fold_metrics.csv"),
            recordings=sha(root/"recordings.csv"),values="saved Gradient SHAP only",clusters=5000,
            hashes={p.name:sha(p) for p in out.glob("*.csv")}))
    print("COMPLETE",len(single),len(table))


if __name__=="__main__":
    run(parser().parse_args())
