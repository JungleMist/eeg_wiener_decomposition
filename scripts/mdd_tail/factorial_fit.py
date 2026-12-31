"""Historical and default 4 s EC classifiers in the crossed sensitivity experiment."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing as mp
from time import monotonic
import numpy as np
from scipy.special import expit

from scripts.icunet_pair.protocol import CH,NAMES,require,sha,as_json
from . import factorial as study,masked_fit as base
from .inventory import parser

JOBS=[(profile,fold,arm) for profile in base.SETTINGS for fold in range(1,6) for arm in study.CELLS]
DATA={}


def design(d,keep):
    """Freeze every window before changing either manipulated factor."""
    require(keep.shape==(529,30) and keep.dtype==bool and keep.sum()==15314 and
            np.all(keep.sum(1)>=5) and d.id.is_unique and d.pid.nunique()==488 and
            d.groupby("pid").cv.nunique().eq(1).all() and d.groupby("pid").diagnosis.nunique().eq(1).all()
            and d[d.cv==0].pid.nunique()==98,"Invalid full-duration historical sample")
    visit,position=np.where(keep)
    subject=np.unique(d.pid,return_inverse=True)[1]
    labels=d.diagnosis.to_numpy(int)[visit]
    folds=d.cv.to_numpy(int)[visit]
    weights=1./(np.bincount(visit)[visit]*np.bincount(subject)[subject[visit]])
    require(np.allclose(np.bincount(subject[visit],weights),1.) and
            np.array_equal(visit,np.repeat(np.arange(len(d)),keep.sum(1))) and
            set(folds)==set(range(6)) and keep[:,-1].sum()==8,"Incorrect historical weighting")
    splits={}
    counts=np.zeros(len(visit),int)
    for f in range(1,6):
        te=np.flatnonzero((folds==0)|(folds==f))
        tr=np.flatnonzero((folds!=0)&(folds!=f))
        require(not set(subject[visit[tr]])&set(subject[visit[te]]) and
                len(np.unique(subject[visit[tr]]))==390-d[d.cv==f].pid.nunique() and
                len(te)+len(tr)==len(visit),"Leakage between persons")
        counts[te]+=1
        splits[f]=(tr,te)
    require(np.array_equal(counts,np.where(folds==0,5,1)),"Incomplete evaluation")
    return dict(index=visit,position=position,y=labels,w=weights/weights.mean(),splits=splits)


def prepare(args):
    d,v,sig,spec,qc=study.checked(args)
    rows=design(d,v["keep"])
    require(len(JOBS)==40 and qc[qc.stage=="model"].min_channels.eq(22).all() and
            np.isfinite(v["X"]).all() and v["X"].shape==(len(rows["index"]),4,len(NAMES)),
            "Unusable inputs")
    meta=dict(dependencies=sig,pack=sha(args.out/"factorial/sealed.json"),code=sha(__file__),
              helpers=sha(base.__file__),versions={p:version(p) for p in ("xgboost","shap","numpy","scipy")})
    key=sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    return d,v,rows,key,meta,spec,qc


def observed(tag):
    return study.CELLS if tag==study.CELLS[0] else (tag,)


def fit_one(job):
    root,key=DATA["folder"],DATA["sig"]
    path=base.directory(root,job)
    path.mkdir(parents=True,exist_ok=True)
    if (path/"receipt.json").exists():
        return base.verify(root,job,key)
    profile,f,train=job
    tr,te=DATA["splits"][f]
    params=dict(DATA["params"]) if profile=="historical" else dict(random_state=42)
    params.update(device="cpu",n_jobs=1)
    model=base.CACHE["clf"](**params)
    weights=base.fold_weights(DATA["w"],tr)
    x=DATA["X"]
    model.fit(x[tr,study.CELLS.index(train)],DATA["y"][tr],sample_weight=weights)
    booster=model.get_booster()
    cfg=json.loads(booster.save_config())["learner"]
    require(cfg["generic_param"]["device"]=="cpu" and int(cfg["generic_param"]["nthread"])==1 and
            booster.num_boosted_rounds()==(300 if profile=="historical" else 100)
            and cfg["objective"]["name"]=="binary:logistic","Estimator configuration drift")
    explainer=base.CACHE["shap"].TreeExplainer(booster)
    require(explainer.feature_perturbation=="tree_path_dependent","Unexpected SHAP semantics")
    out=dict(ch=CH,names=NAMES,tr=tr,te=te,y=DATA["y"][te],training_weights=weights,
             position=DATA["position"][te],visit=DATA["index"][te])
    err=0.
    for arm in observed(train):
        a=x[te,study.CELLS.index(arm)]
        p=model.predict_proba(a)[:,1]
        margin=model.predict(a,output_margin=True)
        phi=np.asarray(explainer.shap_values(a,check_additivity=True))
        bias=float(explainer.expected_value)
        residual=abs(phi.sum(1,dtype=float)+bias-margin).max()
        require(phi.shape==a.shape and np.isfinite(phi).all() and residual<1.e-4 and
                np.allclose(p,expit(margin),atol=1.e-6),"Failed additivity check")
        err=max(err,float(residual))
        out.update({arm+"_"+k:v for k,v in dict(p=p,margin=margin,phi=phi,base=bias).items()})
    model.save_model(path/"model.ubj")
    np.savez_compressed(path/"outputs.npz",**out)
    as_json(path/"receipt.json",dict(key=list(job),sig=key,rounds=booster.num_boosted_rounds(),
        device="cpu",threads=1,err=err,n_train=len(tr),n_eval=len(te),
        hashes={k:sha(path/k) for k in ("outputs.npz","model.ubj")}))
    return base.verify(root,job,key)


def run(args):
    d,v,rows,key,info,spec,_=prepare(args)
    path=args.out/"factorial/models"
    path.mkdir(exist_ok=True)
    DATA.update(**rows,folder=path,sig=key,params=spec["params"],X=v["X"])
    t=monotonic()
    print("VERIFIED",len(d),d.pid.nunique(),len(rows["index"]),len(JOBS),key,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=base.start,mp_context=mp.get_context("fork")) as pool:
        for j,_ in enumerate(pool.map(fit_one,JOBS),1):
            if j==1 or j%5==0:print("CPU",j,len(JOBS),round(monotonic()-t,1),flush=True)
    receipts=[base.verify(path,job,key) for job in JOBS]
    as_json(path/"sealed.json",dict(sig=key,meta=info,receipts=receipts))
    print("COMPLETE",len(receipts),max(q["err"] for q in receipts))


if __name__=="__main__":
    run(parser().parse_args())
