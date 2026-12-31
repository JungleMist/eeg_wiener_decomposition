"""Frozen CPU XGBoost with out-of-sample interventional TreeSHAP and paired nulls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from . import design
from .design import DETAILED, MASKS, TASKS, indices, parts, plan, predictors, names_for
from .features import read_pack
from .protocol import require, SEED, sha, as_json

REPS=199
FITS={"dev":range(1,11),"test":(0,),"null":(0,)}
DATA={}


def permuted_labels(df,r):
    """Flip both states together across all recordings for each person, including the test set."""
    require(1<=r<=REPS,"Bad permutation")
    _,idx=np.unique(df.pid.to_numpy(),return_inverse=True)
    flip=np.random.default_rng(917000+r).integers(0,2,idx.max()+1,dtype=np.int8)
    return df.state.eq("ec").to_numpy(np.int8)^flip[idx]


def jobs(stage):
    if stage=="null":
        for r in range(1,REPS+1):
            for c in DETAILED:
                yield (0,"state",c,f"perm{r:03d}")
        return
    yield from plan(FITS[stage])


def layout(c,run):
    width=333*len(parts(c))
    order=np.arange(width)
    if run=="swap":
        require(width==666,"Swap requires a joint model")
        order=np.r_[order[333:],order[:333]]
    elif run in MASKS:
        order=order[~np.tile(MASKS[run],len(parts(c)))]
    else:
        require(run=="full" or run.startswith("perm"),"Unknown fit")
    require(len(np.unique(order))==len(order) and order.max()<width,"Bad column order")
    return order


def digest(pack_sha):
    return dict(pack=pack_sha,seed=SEED,code=sha(__file__),design=sha(design.__file__),
                dependencies={k:version(k) for k in ("xgboost","shap","scikit-learn","numpy","pandas")})


def path(dest,key):
    fold,task,c,run=key
    return dest/f"fold{fold:02d}"/task/c/run


def completed(folder,contract):
    receipt=folder/"complete.json"
    if not receipt.is_file():
        return
    d=json.loads(receipt.read_text())
    require(d["contract"]==contract and d["device"]=="cpu","Changed fitting contract")
    for name,h in d["hashes"].items():
        require(sha(folder/name)==h,"Changed model output "+str(folder/name))
    return d


def worker_init():
    import xgboost
    import shap
    DATA.update(xgb=xgboost,shap=shap)


def run_job(key):
    fold,task,c,run=key
    folder=path(DATA["dest"],key)
    contract=DATA["contract"]
    cached=completed(folder,contract)
    if cached:
        require(cached["job"]==list(key),"Incorrect resumed fit")
        return cached["error"],True
    folder.mkdir(parents=True,exist_ok=True)
    tr,te,bg,y,other=DATA["splits"][(fold,task)]
    null=run.startswith("perm")
    if null:
        y=DATA["perm"][int(run[4:])-1]
    sel=layout(c,run)
    cols=np.array(names_for(c))[sel]
    x=np.ascontiguousarray(predictors(DATA["a"],c)[:,sel])
    require(len(set(cols))==x.shape[1] and np.isfinite(x).all(),"Ineligible material")
    scaler=StandardScaler().fit(x[tr])
    xt=scaler.transform(x[tr])
    xe=scaler.transform(x[te])
    xb=scaler.transform(x[bg])
    clf=DATA["xgb"].XGBClassifier(random_state=SEED,n_jobs=1,device="cpu")
    clf.fit(xt,y[tr])
    booster=clf.get_booster()
    cfg=json.loads(booster.save_config())["learner"]
    params=cfg["generic_param"]
    require(params["device"]=="cpu" and int(params["nthread"])==1,"Unexpected device/threads")
    require(booster.num_boosted_rounds()==100 and cfg["objective"]["name"]=="binary:logistic",
            "Changed XGBoost defaults")
    prob=clf.predict_proba(xe)[:,1]
    score=clf.predict(xe,output_margin=True)
    require(np.isfinite(score).all() and np.allclose(expit(score),prob,atol=1e-6),"Bad probability")
    z=dict(te=te,y=y[te],p=prob,margin=score,sel=sel)
    if other is not None:
        z["other"]=other
        z["px"]=clf.predict_proba(scaler.transform(x[other]))[:,1]
        require(np.isfinite(z["px"]).all(),"Bad transfer")
    explain=run in ("full","swap") or null
    error=0.
    files=["held.npz"]
    if explain:
        e=DATA["shap"].TreeExplainer(clf,data=xb,model_output="raw",
                                     feature_perturbation="interventional")
        require(len(e.data)==len(bg),"Background size changed")
        phi=np.asarray(e.shap_values(xe,check_additivity=True),float)
        base=float(e.expected_value)
        require(phi.shape==xe.shape and np.isfinite(phi).all(),"Bad SHAP dimensions")
        error=float(abs(phi.sum(1)+base-score).max())
        require(error<1e-4,"SHAP additivity failed")
        z.update(phi=phi,base=base,bg=bg)
        if not null:
            z.update(cols=cols,tr=tr,mean=scaler.mean_,scale=scaler.scale_)
            clf.save_model(folder/"model.ubj")
            as_json(folder/"learner.json",cfg)
            files+=["model.ubj","learner.json"]
    np.savez_compressed(folder/"held.tmp.npz",**z)
    (folder/"held.tmp.npz").replace(folder/"held.npz")
    as_json(folder/"complete.json",dict(contract=contract,job=list(key),device=params["device"],
            threads=int(params["nthread"]),rounds=booster.num_boosted_rounds(),error=error,
            train=len(tr),test=len(te),columns=len(sel),explained=explain,
            hashes={name:sha(folder/name) for name in files}))
    return error,False


def check_stage(dest,stage,contract):
    manifest=json.loads((dest/(stage+".json")).read_text())
    keys=list(jobs(stage))
    require(manifest["contract"]==contract and manifest["fits"]==len(keys),"Incomplete stage")
    for key in keys:
        d=completed(path(dest,key),contract)
        require(d is not None and d["job"]==list(key) and d["error"]<1e-4,"Missing "+str(key))
    return manifest


def main(args):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","Hide CUDA before launch")
    df,a,pack_sha=read_pack(args.root)
    contract=digest(pack_sha)
    dest=args.root/"outputs/models"
    dest.mkdir(exist_ok=True)
    origin=dest/"contract.json"
    if origin.is_file():
        require(json.loads(origin.read_text())==contract,"Different run already in this directory")
    else:
        as_json(origin,contract)
    for earlier in list(FITS)[:list(FITS).index(args.stage)]:
        check_stage(dest,earlier,contract)
    keys=list(jobs(args.stage))
    require(len(set(keys))==len(keys),"Duplicate keys")
    if args.smoke:
        require(args.stage=="dev","No test peek")
        keys=[k for k in keys if k[0]==1 and k[2] in ("raw","ic","g01") and
              k[3] in ("full","no_post_alpha","swap")]
    splits={(f,t):indices(df,f,t) for f in FITS[args.stage] for t in TASKS}
    DATA.update(a=a,dest=dest,splits=splits,contract=contract)
    if args.stage=="null":
        DATA["perm"]=[permuted_labels(df,r) for r in range(1,REPS+1)]
    print("CPU",args.stage,len(keys),"fits",args.workers,"workers",contract,flush=True)
    t=time.monotonic()
    err=0.
    cached=0
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork"),
                             initializer=worker_init) as pool:
        for i,(delta,hit) in enumerate(pool.map(run_job,keys,chunksize=1),1):
            err=max(delta,err)
            cached+=hit
            if i==1 or i%50==0 or i==len(keys):
                print(f"{args.stage} {i}/{len(keys)} {time.monotonic()-t:.1f}s "
                      f"reuse={cached} worst_additivity={err:.8g}",flush=True)
    label="smoke" if args.smoke else args.stage
    as_json(dest/(label+".json"),dict(contract=contract,fits=len(keys),cached=cached,
            seconds=time.monotonic()-t,max_error=err,workers=args.workers))
    if not args.smoke:
        check_stage(dest,label,contract)
    print("SEALED",label,len(keys),flush=True)


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--stage",choices=FITS,required=True)
    cli.add_argument("--workers",type=int,default=10)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    with (args.root/"outputs/models.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
