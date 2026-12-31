"""Isolate EDF step size in the previously selected 0.02-rad coherent 4 s classifier.

Use only the first 8 complete historical decomposition blocks, all >22 s
away from termination. Filter the truncated arrays, intersect with the
previous Raw-derived mask and keep exactly the same windows in every arm.
The paired S bank is a QC witness and is never substituted into a C model.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from eeg_bg.features.extraction import extract_epoch_features_for_layout
from eeg_bg.features.connectivity import connectivity_features_for_layout
from scripts.icunet_pair.protocol import CH,GROUPS,PAIRS,NAMES,sha,group_check,order_check,as_json,require
from scripts.icunet_pair.source import ensure_cpu
from .inventory import parser,checked_files
from . import legacyproof, legacy_wave as lw, native, archive
SECONDS=96
NW=24
WIDTH=96*250
# Steps in microvolts. The first and third approximate the training-only
# subject-level medians among late and early terminations, rounded once.
LEVELS={"fine":.015, "middle":.060, "coarse":.120}
NATIVE=("raw","s_float","float","s_archived","archived","early","centered",*LEVELS)
PRED=("raw","float","archived","early","middle","centered","fine","coarse")
USE=[NATIVE.index(s) for s in PRED]
SIGNAL=Path(__file__).resolve().parents[2]/"eeg_bg"/"features"


def digest(s):
    return hashlib.sha256("\n".join(map(str,s)).encode()).hexdigest()


def design_row(item):
    i,row=item
    r=native.read(row["path"],state="ec",compare=False,expect=row["sha"])
    native.source_check(r)
    raw=resample(r.x)[:,:15000]
    native.waveform(raw,125,CH)
    flags=abs(raw).reshape(22,30,500).max((0,2))<=200.
    if flags.sum()<5:
        return None
    meta,spec,coh=archive.paths(Path(row["path"]),"g0.02","ec")
    return [int(i),int(row["cv"]),"".join(map(str,flags.astype(int))),sha(meta),sha(spec),sha(coh)]


def derive_folds(frame):
    from sklearn.model_selection import train_test_split,StratifiedKFold
    people=frame[["pid","diagnosis"]].drop_duplicates().sort_values("pid")
    require(people.pid.is_unique,"Mixed labels within person")
    dev,hold=train_test_split(people,test_size=.2,stratify=people.diagnosis,random_state=42)
    dev=dev.sort_values("pid").reset_index(drop=True)
    folds={p:0 for p in hold.pid}
    kfold=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    for k,(_,va) in enumerate(kfold.split(dev,dev.diagnosis),1):
        folds.update({p:k for p in dev.pid.iloc[va]})
    return frame.pid.map(folds).astype(int)


def preliminary(args):
    """Never receive row metadata. Independently reconstruct the split and masks in situ."""
    ensure_cpu()
    src,_=checked_files(args)
    d=src.query("state=='ec'").sort_values(["pid","session"]).reset_index(drop=True)
    d["cv"]=derive_folds(d)
    require(d.cv.eq(0).eq(d.fold==0).all(),"Wrong historical holdout")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[x for x in pool.map(design_row,enumerate(d.to_dict("records")),chunksize=3) if x]
    chosen=d.loc[[row[0] for row in jobs]]
    require(len(jobs)==529 and chosen.pid.nunique()==488 and sum(r[2].count("1") for r in jobs)==15314,
            "Masked cohort differs from published scope")
    params=dict(colsample_bytree=1.,device="cpu",learning_rate=.05,max_depth=3,n_estimators=300,
        n_jobs=8,objective="binary:logistic",random_state=42,reg_lambda=1.,subsample=1.,tree_method="hist")
    design=dict(jobs=jobs,order=digest(d.id),source=digest(d.sha),settings=params,
                preflight=sha(args.out/"private/preflight.csv"))
    f=args.out/"private/masked_independent.json"
    if f.exists():
        require(json.loads(f.read_text())==design,"Prior design changed")
    else:
        as_json(f,design)
    print("DERIVED",len(jobs),hashlib.sha256(json.dumps(design,sort_keys=True).encode()).hexdigest())


def inputs(args):
    ensure_cpu()
    f=args.out/"private/masked_independent.json"
    plan=json.loads(f.read_text())
    src,_=checked_files(args)
    d=src.query("state=='ec'").sort_values(["pid","session"]).reset_index(drop=True)
    require(digest(d.id)==plan["order"] and digest(d.sha)==plan["source"] and
           plan["preflight"]==sha(args.out/"private/preflight.csv") and
           plan["settings"]["device"]=="cpu" and plan["settings"]["n_estimators"]==300,
            "Unexpected inputs")
    cv=pd.DataFrame(plan["jobs"],columns=["row","cv","mask","meta","spec","coh"]).set_index("row")
    frame=d.loc[cv.index].join(cv).reset_index(drop=True)
    times=pd.read_csv(args.out/"private/recordings.csv").set_index("id").loc[frame.id]
    require(np.array_equal(times.sha,frame.sha) and cv.index.is_unique and len(frame)==529
            and frame.pid.nunique()==488 and frame[frame.cv==0].pid.nunique()==98 and
            frame.groupby("pid").cv.nunique().eq(1).all() and frame.fold.eq(0).eq(frame.cv==0).all()
            and set(frame.cv)==set(range(6)) and frame["mask"].str.len().eq(30).all()
            and int(frame["mask"].str.count("1").sum())==15314,"Historical masks or folds changed")
    for field in ("seconds","jump_s","jump_sample_right","strong","lag_500"):
        frame[field]=times[field].to_numpy()
    scripts=[__file__,lw.__file__,legacyproof.__file__,native.__file__,archive.__file__]
    require(np.array_equal(derive_folds(d).loc[cv.index],frame.cv),"Fold mismatch")
    specs=dict(study=sha(f),config=group_check(),duration=SECONDS,predictors=PRED,branches=NATIVE,
        levels=LEVELS,source=sha(args.out/"private/recordings.csv"),
        versions={k:version(k) for k in ("mne","numpy","pandas","scipy","scikit-learn","xgboost")},
        files={Path(x).name:sha(x) for x in scripts},params=plan["settings"],
        features={x.name:sha(x) for x in sorted(SIGNAL.glob("*.py"))})
    code=hashlib.sha256(json.dumps(specs,sort_keys=True).encode()).hexdigest()
    return frame,specs,code


def resample(x):
    """Same MNE IIR and FFT as the historical 4 s pipeline, in volts internally."""
    import mne
    y=mne.filter.filter_data(x*1.e-6,250.,1.,45.,method="iir",verbose="ERROR")
    return mne.filter.resample(y,up=1,down=2,npad="auto",pad="auto",verbose="ERROR")*1.e6


def rounded(x,spacing,intercept=0.):
    require(spacing>0 and np.isfinite(intercept),"Bad ADC spacing")
    code=np.rint((x-intercept)/spacing)
    y=intercept+spacing*code
    require(abs(y-x).max()<=.50001*spacing,"Grid rounding drift")
    # Fixed steps are a resolution-only intervention. Do not introduce clipping.
    return y,int((abs(code)>32767).sum())


def reference(row):
    path=Path(row["path"])
    r,x=legacyproof.source(row)
    source=group_check(r.names,GROUPS,tuple(n for n in r.names if n not in CH))
    require(source["targets"]==22 and len(r.names)==32,"Wrong model channels")
    m,s,c=archive.paths(path,"g0.02","ec")
    require(sha(m)==row["meta"],"Changed diagnostics")
    q=archive.diagnostic(m,path.stem,"g0.02")[:,:8]
    ss=native.read(s,state="ec",expect=row["spec"],component=True,compare=False)
    cc=native.read(c,state="ec",expect=row["coh"],component=True,compare=False)
    order_check(ss.names,r.names);order_check(cc.names,r.names)
    # Only the first 8 blocks contribute. Their farthest sample is at 97.496 s.
    blocks=[lw.block(x[:,max(0,k*lw.EPOCH-lw.HALF):(k+1)*lw.EPOCH+lw.HALF]) for k in range(8)]
    diagnostics=np.stack([o[2] for o in blocks],axis=2)
    require(np.array_equal(q[0],diagnostics[0,0]) and np.allclose(q[1:],diagnostics[0,1:],
           atol=1.e-6,rtol=1.e-8) and not (q[0]==2).any(),"Unresolved source coefficient")
    retries=[(i,*v) for i,b in enumerate(blocks) for v in b[3]]
    data,_=lw.assess(x[:,:WIDTH],lw.combine(blocks,1),diagnostics,retries,250)
    u,a,b=data[:3]*1.e6
    uv=ss.x[:,:WIDTH]
    vv=cc.x[:,:WIDTH]
    steps=[float(o.step[o.picks[0]]) for o in (ss,cc)]
    require(all(np.ptp(o.step[o.picks])==0 for o in (ss,cc)),"Mixed EEG calibration")
    err=[np.max(abs(a-uv))/steps[0],np.max(abs(b-vv))/steps[1]]
    require(max(err)<.501 and np.max(abs(u-(a+b)))<1.e-6 and
            np.max(abs(u-(uv+vv)))<sum(steps)*.501+1.e-7,"Waveform mismatch")
    full=resample(r.x)[:,:15000]
    native.waveform(full,125,CH)
    actual=abs(full).reshape(22,30,500).max(axis=(0,2))<=200
    require("".join(map(str,actual.astype(int)))==row["mask"],"Archived mask mismatch")
    return u,a,b,uv,vv,steps,err,actual[:NW],q


def feature(x):
    p=extract_epoch_features_for_layout(x,CH,125.,CH,PAIRS,nperseg=500,freq_band=(1.,45.))
    c=connectivity_features_for_layout(x,CH,125.,CH,PAIRS,nperseg=250)
    v=np.r_[p,c].astype(np.float32)
    require(v.shape==(333,) and np.isfinite(v).all() and
            np.allclose(v[5:198:9],x.var(axis=1),rtol=2.e-5,atol=1.e-25),"Column layout or activity drift")
    return v


def diagnose(v,post,gate):
    def flat(x):
        require(x.shape[0:3]==(len(NATIVE),22,NW) and np.isfinite(x).all(),"Invalid bank")
        return np.ptp(x,axis=3)==0
    initial=flat(v)
    final=flat(post)
    zero=initial&(v[:,:,:,0]==0)
    original=initial[2]
    for h,j in np.argwhere(original):
        idx=[j//3-1,j//3] if j%3==0 and j else [j//3]
        require(zero[2,h,j] and ((gate[0,idx,h]==1)|(gate[3,idx,h]==0)).all(),
               "Unexplained pre-filter C gate")
    require(not initial[[0,1]].any() and not (final&~initial).any() and
            (~initial).any(axis=(1,2)).all() and (~final).any(axis=(1,2)).all(),
            "Degenerate raw input, generated bank or post-filter window")
    return np.stack([initial,zero,final,final&(post[:,:,:,0]==0)])


def extract(row):
    raw,s,c,s_hist,c_hist,steps,err,old,diag=reference(row)
    bounds=np.array([c.min(),c.max()])
    grid=np.ptp(bounds)/65534
    local,n=rounded(c,grid,bounds.mean())
    require(n==0,"Early quantization outside range")
    artificial=[rounded(c,z) for z in (steps[1],*LEVELS.values())]
    waves=np.stack([raw,s,c,s_hist,c_hist,local,*[z[0] for z in artificial]])
    v=waves.reshape(len(NATIVE),22,NW,1000)
    post=resample(waves.reshape(-1,WIDTH)).reshape(len(NATIVE),22,NW,500)
    masks=diagnose(v,post,diag)
    clean=abs(post[0]).max((0,2))<=200
    accept=old&clean
    require(accept.sum()>=5,"Too few matched early windows")
    matrices=np.stack([np.stack([feature(post[i,:,t]) for i in USE]) for t in np.where(accept)[0]])
    return dict(X=matrices,usable=accept,legacy=old,recalculated=clean,masks=masks,diag=diag,
        spacing=np.array(steps+[grid]),error=np.asarray(err),wide=np.array([k[1] for k in artificial]),
        rms=np.sqrt(np.mean(v**2,axis=(1,3))),residual=np.sqrt(np.mean((v[4:]-v[2])**2,axis=(1,3))))


def work(job):
    row,dest,sig=job
    key=row["id"]
    p=dest/(key+".npz")
    stamp=dest/(key+".json")
    if not stamp.exists():
        x=extract(row)
        partial=p.with_suffix(".tmp.npz")
        np.savez(partial,**x,id=key,sig=sig,ch=CH,names=NAMES,profiles=PRED,branches=NATIVE)
        partial.replace(p)
        as_json(stamp,dict(sha=sha(p),sig=sig))
    z=json.loads(stamp.read_text())
    require(z["sha"]==sha(p) and z["sig"]==sig,"Changed intermediate")
    with np.load(p,allow_pickle=False) as a:
        require(str(a["id"])==key and str(a["sig"])==sig,"Stale cache")
        for field,ref in (("ch",CH),("names",NAMES),("profiles",PRED),("branches",NATIVE)):
            order_check(a[field],ref)
        data={k:a[k] for k in a.files if k not in ("id","sig","ch","names","profiles","branches")}
    pre,zero,post,post0=data["masks"]
    valid=data["usable"]
    require(valid.shape==(NW,) and valid.sum()>=5 and np.array_equal(valid,data["legacy"]&data["recalculated"])
        and data["X"].shape==(int(valid.sum()),len(PRED),333) and np.isfinite(data["X"]).all()
        and pre.shape==(len(NATIVE),22,NW) and not (post&~pre).any() and not (zero&~pre).any()
        and not (post0&~post).any() and (~post[...,valid]).any((1,2)).all()
        and data["diag"].shape==(5,8,22) and np.isin(data["diag"][0],[0,1]).all(),
        "Unusable masked arm")
    return key,data,z["sha"]


def check_coverage(df,data):
    rows=[]
    for fold,v in df.groupby("cv"):
        valid=data["usable"][v.index]
        for j,n in enumerate(NATIVE):
            masks=data["masks"][v.index,: ,j]
            for tag,A in (("native",0),("model",2)):
                flat=masks[:,A];zero=masks[:,A+1]
                nonflat=~flat&valid[:,None,:]
                eligible=valid.sum()*22
                blank=~nonflat.any(axis=2)
                rows.append(dict(fold=fold,bank=n,stage=tag,n=len(v),windows=valid.sum(),actual=22,missing=0,
                     denominator=eligible,nonflat=nonflat.sum(),zero=(zero&valid[:,None,:]).sum(),
                     constant=((flat&~zero)&valid[:,None,:]).sum(),whole_channel=blank.sum(),
                     lowest=nonflat.sum(1)[valid].min(),affected_records=blank.any(1).sum(),
                     affected_people=v.pid[blank.any(1)].nunique(),**dict(zip(CH,nonflat.sum((0,2))))))
    return pd.DataFrame(rows)


def checked(args):
    d,spec,sig=inputs(args)
    base=args.out/"masked"
    info=json.loads((base/"sealed.json").read_text())
    require(info["sig"]==sig and all(sha(base/k)==v for k,v in info["files"].items()),"Changed trial evidence")
    with np.load(base/"pack.npz",allow_pickle=False) as a:
        order_check(a["channels"],CH);order_check(a["names"],NAMES)
        order_check(a["profiles"],PRED);order_check(a["branches"],NATIVE)
        require(np.array_equal(a["ids"],d.id),"Bank order drift")
        u={k:a[k] for k in a.files if k not in ("ids","channels","profiles","names","branches")}
    coverage=check_coverage(d,u)
    pd.testing.assert_frame_equal(coverage,pd.read_csv(base/"coverage.csv"),check_dtype=False,check_exact=True)
    status=u["diag"][:,0]
    require(status.shape==(529,8,22) and np.isin(status,[0,1]).all() and
            np.isfinite(u["diag"]).all() and np.array_equal(status==1,u["diag"][:,1]<.15)
            and u["X"].shape==(u["usable"].sum(),len(PRED),333) and np.isfinite(u["X"]).all()
            and not u["masks"][:,0,:2].any() and np.max(u["error"])<.501
            and u["usable"].sum(1).min()>=5 and np.all((coverage.nonflat+coverage.zero+
                          coverage.constant)==coverage.denominator),"Unverified support or status")
    return d,u,info,coverage


def run(args):
    if args.prepare:
        preliminary(args)
        return
    d,spec,sig=inputs(args)
    dest=args.out/"private/masked"/sig
    base=args.out/"masked"
    dest.mkdir(exist_ok=True,parents=True)
    base.mkdir(exist_ok=True)
    use=d
    if args.smoke:
        use=pd.concat([d.groupby(["diagnosis","seconds"]).head(1),d[~d.strong]]).drop_duplicates("id")
    jobs=[(r,dest,sig) for r in use.to_dict("records")]
    loaded=[];refs={};start=monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(key,v,h) in enumerate(pool.map(work,jobs),1):
            loaded.append(v);refs[key]=h
            if i==1 or i%20==0 or i==len(jobs):
                print("VERIFIED",i,len(jobs),int(v["usable"].sum()),round(monotonic()-start,1),flush=True)
    if args.smoke:return
    data={k:(np.concatenate if k=="X" else np.stack)([v[k] for v in loaded]) for k in loaded[0]}
    np.savez(base/"pack.npz",**data,ids=d.id.to_numpy(str),channels=CH,profiles=PRED,names=NAMES,branches=NATIVE)
    check_coverage(d,data).to_csv(base/"coverage.csv",index=False)
    as_json(base/"hashes.json",refs)
    as_json(base/"sealed.json",dict(sig=sig,spec=spec,files={k:sha(base/k) for k in
        ("pack.npz","coverage.csv","hashes.json")}))
    checked(args)
    print("SEALED",len(jobs),data["X"].shape,flush=True)


def cli():
    p=parser()
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--smoke",action="store_true")
    return p


if __name__=="__main__":
    run(cli().parse_args())
