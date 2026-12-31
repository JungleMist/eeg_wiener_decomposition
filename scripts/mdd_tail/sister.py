"""Exposure audit of dependent studies. Read-only of archives, no classifier fits."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scripts.icunet_pair.features import profile
from scripts.icunet_pair.protocol import require,group_check,CH,GROUPS,PAIRS,order_check,sha,as_json,map_channels
from scripts.icunet_pair.study import write_tables
from scripts.icunet_pair.source import ensure_cpu
from . import steps
from .inventory import checked_files,parser
from .native import read,source_check,waveform,EEG
from .historical import source
from .cohort import Cohort


def inspect(row):
    import mne
    r=read(row["path"],state=row["state"],expect=row["sha"])
    source_check(r)
    with mne.io.read_raw_edf(row["path"],verbose="ERROR") as raw:
        x=raw.get_data(picks=list(CH))*1e6
    require(np.allclose(x,r.x,rtol=0,atol=1.e-6),"Wrong electrodes")
    if row["state"]=="eo":
        # Validate the original Raw block embedded in the stacked-fusion cache.
        z=resample_poly(x[:,:30000],125,250,axis=-1).astype(np.float32)
        waveform(z,125,CH)
        return profile(z)
    fields,_,dc,p=steps.locked_fit(r.x)
    require(fields["lag_500"]==row["lag"] and steps.fit_criteria(fields)==row["strong"],
            "Mask-audit clock drift")
    y=steps.remove(x,fields,dc)
    pair=np.vstack([x,y])*1.e-6
    # 29 uses FIR then trims to the shorter bank. The classifier uses IIR, resamples,
    # and truncates. 30 truncates to 120 s without re-filtering the input EEG.
    a=mne.filter.filter_data(pair,250.,1.,45.,method="fir",verbose="ERROR")
    b=mne.filter.filter_data(pair,250.,1.,45.,method="iir",verbose="ERROR")
    b=mne.filter.resample(b,up=1,down=2,npad="auto",pad="auto",verbose="ERROR")
    output=[]
    for tag,z,hz in (("native",pair,250),("cluster",a,250),("classifier",b,125)):
        u,w=(z[:,:120*hz].reshape(2,22,-1)*1e6)
        for v in (u,w):
            waveform(v,hz,CH)
        e=u.reshape(22,30,-1)
        peaks=abs(e).max((0,2))
        prediction=abs(w.reshape(22,30,-1)).max((0,2))
        good=peaks<=200
        rms=np.sqrt(np.mean(((u-w).reshape(22,30,-1))**2,axis=(0,2)))
        changes=(prediction<=200)!=good
        output.append(dict(id=row["id"],state="ec",method=tag,strong=row["strong"],
            diagnosis=row["diagnosis"],n_good=good.sum(),include=good.sum()>=5,
            n_good_sub=(prediction<=200).sum(),n_flipped=changes.sum(),kept_cut=good[-1],
            kept_pen=good[-2],kept_pre=good[-3],rms_cut=rms[-1],rms_pen=rms[-2],rms_pre=rms[-3],
            rms_prior=rms[:-3].max(),n_gt1=((rms>1)&good).sum(),n_gt10=((rms>10)&good).sum(),
            n_gt01=((rms>.1)&good).sum(),ever_gt1=bool(((rms>1)&good).any()),
            raw_valid=660,windows="".join(map(str,good.astype(int)))))
    return output


def archives(args,df,mask,features):
    base=args.out.parent
    stack=base/"mdd_eo_stacked_fusion"
    other=base/"tdbrain_ec_ecmad_classifier"
    hashes={}
    def read_table(path):
        hashes[str(path.relative_to(base))]=sha(path)
        return pd.read_csv(path)
    info=json.loads((stack/"dataset_manifest.json").read_text())
    for col,name in [("dataset","dataset.npz"),("recordings","recordings.csv"),("splits","splits.csv")]:
        require(sha(stack/name)==info[col+"_sha256"],"Changed fusion source")
    se=info["feature_settings"]
    require(not info["recompute_features"] and se["duration_sec"]==120 and se["model_sfreq"]==125
            and se["power_size"]==243 and se["connectivity_size"]==90,"Historical input mismatch")
    eo=df[df.state=="eo"]
    with np.load(stack/"dataset.npz",allow_pickle=False) as z:
        idx=pd.Index([p+"_"+s+"_eo" for p,s in zip(z["participant_ids"],z["sessions"],strict=True)])
        x=eo.set_index("id").loc[idx]
        old=np.c_[z["power_raw"],z["conn_raw"]]
        new=np.stack([features[i] for i in idx])
        require(idx.is_unique and old.shape==new.shape==(530,333) and np.array_equal(x.diagnosis,z["labels"])
                and np.isfinite(old).all(),"Stacked source drift")
        err=abs(old.astype(float)-new)
        identical=(old==new).all(1)
        comparison=dict(exact=int(identical.sum()),total=len(idx),exact_columns=int((old==new).sum()),
                        max_abs=float(err.max()),median_abs=float(np.median(err)),
                        rel_l2=float(np.linalg.norm(err)/np.linalg.norm(old)))
    scores=[]
    predictions=read_table(stack/"summary/participant_predictions.csv")
    original=read_table(stack/"summary/group_summary.csv").set_index("group")
    for split,role in (("dev","validation"),("test","test")):
        pop=Cohort(df,"eo",split)
        for k,u in predictions[predictions.split.eq(role)].groupby("group"):
            ids=u.groupby("participant_id").pred_proba.mean()
            require(np.array_equal(ids.index,pop.ids) and
                np.array_equal(u.groupby("participant_id").true_label.first(),pop.y)
                and u.groupby("participant_id").fold.nunique().eq(10 if split=="test" else 1).all(),
                "Fusion extent changed")
            p=ids.to_numpy()
            met,_,_=pop.empirical(p)
            require(abs(met["auc"]-original.loc[k,"test_auroc" if split=="test" else "val_auroc"])<1e-7,
                    "Old fusion performance mismatch")
            scores.append(dict(**pop.meta,analysis="stacked",model=k,**met,**pop.overlap(p)))
    cfg=json.loads((other/"run_config.json").read_text())
    order_check(cfg["channels"])
    require(group_check(CH,cfg["channel_groups"])==group_check() and
        cfg["preprocessing"]==dict(artifact_uv=200.,bandpass=[1.,45.],duration_sec=120.,epoch_sec=4.,
                                  min_windows=5,sfreq=125.),"Different TDbrain mask")
    rec=read_table(other/"recordings.csv")
    rec["id"]=rec.participant_id+"_"+rec.session+"_ec"
    saved=read_table(other/"prepare_status.csv").merge(rec,on="recording_id",validate="one_to_one")
    actual=mask[mask.method.eq("classifier")&mask.include].set_index("id")
    require(len(actual)==len(saved) and set(saved.id)==set(actual.index) and
            np.array_equal(saved.n_windows,actual.loc[saved.id].n_good),"Classifier mask mismatch")
    cluster=read_table(base/"tdbrain_clustering/labels_recording.csv")
    cluster=cluster[cluster.cohort.isin(("Control","MDD"))].copy()
    cluster["id"]=cluster.subject+"_"+cluster.session+"_ec"
    active=mask[mask.method=="cluster"].set_index("id")
    require(cluster.id.is_unique and set(cluster.id)<=set(active.index),"Unknown clustered records")
    exact_cluster=active.loc[cluster.id,"n_good"].to_numpy()==cluster.n_good.to_numpy()
    held=read_table(other/"predictions/test_ensemble.csv").sort_values("participant_id")
    validation=read_table(other/"summary/validation_oof_methods.csv")
    old=read_table(other/"summary/metrics.csv").set_index("method")
    included=df[df.id.isin(actual.index)].reset_index(drop=True).copy()
    included["fold"]=np.where(included.pid.isin(held.participant_id),0,1)
    for split in ("dev","test"):
        pop=Cohort(included,"ec",split)
        for key in old.index:
            g=held if split=="test" else validation[validation.method==key].sort_values("participant_id")
            require(np.array_equal(g.participant_id,pop.ids) and np.array_equal(g.label,pop.y),
                    "Secondary predictions misaligned")
            p=g[key if split=="test" else "pred_proba"].to_numpy()
            met,_,_=pop.empirical(p)
            require(split!="test" or abs(met["auc"]-old.loc[key,"auroc"])<1e-7,"Classifier metrics changed")
            scores.append(dict(**pop.meta,analysis="masked",model=key,**met,**pop.overlap(p)))
    mask["in_29"]=mask.id.isin(cluster.id)
    mask["in_5fold"]=mask.id.isin(actual.index)
    summary=[]
    for method,z in mask.groupby("method"):
        use=z.in_29 if method=="cluster" else z.in_5fold if method=="classifier" else z.include
        for t in (0,1,"all"):
            u=z[use] if t=="all" else z[use&z.diagnosis.eq(t)]
            s=u[u.strong]
            summary.append(dict(method=method,diagnosis=t,n=len(u),strong=len(s),good=int(u.n_good.sum()),
                  keeps_cut=u.kept_cut.sum(),keeps_pen=u.kept_pen.sum(),keeps_pre=u.kept_pre.sum(),
                  changed_masks=s.n_flipped.sum(),changed_gt1=s.ever_gt1.sum(),
                  kept_strong=s.n_good.sum(),kept_gt01=s.n_gt01.sum(),kept_gt1=s.n_gt1.sum(),
                  kept_gt10=s.n_gt10.sum(),rms_pen=s.loc[s.kept_pen,"rms_pen"].median(),
                  rms_pre=s.loc[s.kept_pre,"rms_pre"].median(),rms_before108=s.rms_prior.median()))
    out=args.out/"dependents"
    write_tables(out,dict(masks=summary,performance=scores))
    mask.to_csv(args.out/"private/mask_audit.csv",index=False)
    as_json(out/"receipt.json",dict(code=sha(__file__),stack_sha=info["dataset_sha256"],
        original_metrics=hashes,eo_raw_reproduction=comparison,mask5=len(actual),
        mask5_kept=int(actual.n_good.sum()),mask29=int(exact_cluster.sum()),n29=len(cluster),
        mask29_kept=int(cluster.n_good.sum()),mask_sha=sha(args.out/"private/mask_audit.csv"),
        hashes={p.name:sha(p) for p in out.glob("*.csv")}))
    print("VERIFIED",comparison,"mask",len(actual),int(exact_cluster.sum()),len(cluster))
    print(pd.DataFrame(summary).query("diagnosis=='all'").round(4).to_string(index=False))


def run(args):
    ensure_cpu()
    df=source(args)
    rows,_=checked_files(args)
    rows["lag"]=df.lag_500
    rows["strong"]=df.strong
    jobs=rows.to_dict("records")
    m=[];features={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(inspect,jobs,chunksize=6)):
            if jobs[i]["state"]=="ec": m.extend(result)
            else: features[jobs[i]["id"]]=result
    mask=pd.DataFrame(m)
    mask.to_csv(args.out/"private/mask_audit.csv",index=False)
    np.savez(args.out/"private/eo_raw.npz",**features)
    archives(args,df,mask,features)


if __name__=="__main__":
    run(parser().parse_args())
