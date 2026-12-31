"""CPU-only replay of the original 12 s MDD XGBoost evaluation scheme.

The recovered floating-point banks include bounded numerical retries. They
are compared to, and never presented as, the original quantized files.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
from time import monotonic
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from scripts.icunet_pair.protocol import CH,PAIRS,NAMES,as_json,sha,group_check,require,order_check
from .inventory import parser
from .legacy_features import checked
from .legacy_wave import PHASES,ARMS,CONDITIONS,BANKS

DATA={}


def verify(args):
    """Recheck sealed wave evidence and feature alignment on fresh and resumed runs."""
    require(args.server,"Run model fitting on the CPU server")
    df,a,q=checked(args)
    require(len(df)==1064 and df.groupby("pid").diagnosis.nunique().eq(1).all()
        and set(df.fold)==set(range(11)) and df.groupby("pid").fold.nunique().eq(1).all()
        and q["rows"]==1064 and q["contract"]["groups"]==group_check(),"Unverified inputs")
    retries=pd.read_csv(args.out/"legacy/retries.csv")
    info=[]
    for tag,(lo,hi) in ARMS.items():
        st=a[tag+"_diag"][:, :, 0]
        reason=a[tag+"_diag"][:, :, 1]
        require(st.shape==(len(df),4,(hi-lo)//12,22) and np.isin(st,[0,1,2]).all()
                and np.array_equal(st==1,reason<.15),"Bad status")
        affected={(df.id[i],PHASES[j],k,CH[l]) for i,j,k,l in np.argwhere(st==2)}
        rr=retries[retries.arm==tag]
        require(affected==set(zip(rr.id,rr.phase,rr.epoch,rr.channel)) and
                (rr.before>50).all() and (rr.after<=50).all() and (rr.loading>1e-4).all(),
                "Unresolved numerical diagnostics")
        original=a[tag+"_orig"]
        mask=a[tag+"_flat"]
        require(mask.shape==original.shape==(len(df),9,22,(hi-lo)//4)
                and not (mask&~original).any() and (~mask).any((2,3)).all()
                and not original[:,0].any() and not original[:,1::2].any()
                and np.isfinite(a[tag+"_X"]).all() and a[tag+"_X"].shape==(len(df),9,333),
                "Nonfinite, flat, or missing branch")
        require(len(NAMES)==333 and len(PAIRS)==9 and len(set(NAMES))==333,"Wrong predictors")
        order_check(a["banks"],BANKS);order_check(a["names"],NAMES);order_check(a["channels"])
        for s in ("ec","eo"):
            for fold in range(11):
                idx=df.index[(df.state==s)&(df.fold==fold)].to_numpy()
                for j,g in enumerate(PHASES):
                    status=st[idx,j]
                    expected=len(idx)*(hi-lo)//12*4
                    processed=(status==0).sum()
                    skipped=(status==1).sum()
                    repaired=(status==2).sum()
                    require(expected>0 and processed+skipped+repaired==status.size,"Group failure")
                    info.append(dict(state=s,fold=fold,n=len(idx),arm=tag,phase=g,
                        planned=expected,executed=expected,processed=processed,below=skipped,
                        bounded=repaired,evaluated=status.size))
    signature=dict(pack=q["files"]["features.npz"],evidence=q["sig"],fit=sha(__file__),
            versions={k:version(k) for k in ("xgboost","scikit-learn","shap","numpy","pandas")})
    sig=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    return df,a,signature,sig,pd.DataFrame(info)


def selectors(df,state,fold):
    require(state in ("ec","eo") and fold in range(1,11),"Wrong split")
    base=(df.state==state)
    tr=np.where(base&(df.fold!=fold)&(df.fold>0))[0]
    te=np.where(base&df.fold.isin((0,fold)))[0]
    require(len(te)+len(tr)==(534 if state=="ec" else 530) and set(df.pid[tr]).isdisjoint(df.pid[te])
            and df.pid[te][df.fold[te]==0].nunique()==(99 if state=="ec" else 98)
            and df.diagnosis[tr].nunique()==2 and df.diagnosis[te].nunique()==2,"Split drift")
    return tr,te


def matrix(a,tag,name):
    index=CONDITIONS[name]
    banks=[BANKS[i] for i in index]
    if len(index)==2:
        require(name.endswith("_combo") and banks==[name[:-5]+x for x in ("specific","coherent")],
                "Bank order changed")
    else:
        require(name==banks[0],"Wrong branch")
    return np.ascontiguousarray(np.concatenate([a[tag+"_X"][:,j] for j in index],axis=1))


def initialize():
    import xgboost
    import shap
    DATA.update(xgb=xgboost,shap=shap)


def keys():
    return [(s,f,t,k) for f in range(1,11) for s in ("ec","eo") for t in ARMS for k in CONDITIONS]


def location(root,key):
    s,f,t,k=key
    return root/s/f"fold{f:02d}"/t/k


def recover(root,key,sig):
    p=location(root,key)
    z=json.loads((p/"receipt.json").read_text())
    require(z["sig"]==sig and z["job"]==list(key) and z["max_error"]<1e-4 and z["rounds"]==100
            and z["device"]=="cpu" and z["threads"]==1 and z["hashes"]=={
                k:sha(p/k) for k in ("values.npz","model.ubj")},"Invalid legacy model receipt")
    return z


def fit_one(key):
    state,f,tag,k=key
    root=DATA["root"];sig=DATA["sig"]
    p=location(root,key)
    if (p/"receipt.json").exists():
        return recover(root,key,sig)
    df=DATA["df"];a=DATA["arrays"]
    tr,te=DATA["selectors"][state,f]
    y=df.diagnosis.to_numpy(np.int8)
    x=matrix(a,tag,k)
    p.mkdir(parents=True,exist_ok=True)
    scaler=StandardScaler().fit(x[tr])
    model=DATA["xgb"].XGBClassifier(device="cpu",n_jobs=1)
    model.fit(scaler.transform(x[tr]),y[tr])
    booster=model.get_booster()
    cfg=json.loads(booster.save_config())["learner"]
    require(cfg["generic_param"]["device"]=="cpu" and int(cfg["generic_param"]["nthread"])==1
            and cfg["objective"]["name"]=="binary:logistic" and booster.num_boosted_rounds()==100,
            "Incorrect model/device")
    ex=DATA["shap"].TreeExplainer(booster)
    require(ex.feature_perturbation=="tree_path_dependent","SHAP configuration changed")
    banks=tuple(BANKS[i] for i in CONDITIONS[k])
    z=dict(tr=tr,te=te,labels=y[te],mean=scaler.mean_,scale=scaler.scale_,banks=banks,names=NAMES)
    error=0.
    for target in ARMS if tag=="full" else (tag,):
        v=scaler.transform(matrix(a,target,k)[te])
        prob=model.predict_proba(v)[:,1]
        score=model.predict(v,output_margin=True)
        phi=np.asarray(ex.shap_values(v,check_additivity=True),float)
        err=abs(phi.sum(1)+float(ex.expected_value)-score).max()
        require(np.isfinite(phi).all() and phi.shape==v.shape and np.allclose(prob,expit(score),atol=1e-6)
                and err<1e-4,"Prediction or SHAP failed")
        error=max(error,float(err))
        z.update({target+"_p":prob,target+"_margin":score,target+"_phi":phi,target+"_base":float(ex.expected_value)})
    np.savez_compressed(p/"values.npz",**z)
    model.save_model(p/"model.ubj")
    as_json(p/"receipt.json",dict(job=key,sig=sig,device="cpu",threads=1,rounds=100,max_error=error,
        train=len(tr),held=len(te),hashes={n:sha(p/n) for n in ("values.npz","model.ubj")}))
    return recover(root,key,sig)


def run(args):
    df,a,signature,sig,audit=verify(args)
    root=args.out/"legacy"/"models"
    root.mkdir(exist_ok=True,parents=True)
    audit.to_csv(root/"prechecks.csv",index=False)
    print("PREFLIGHT",len(df),int(audit.planned.sum()),int(audit.bounded.sum()),sig,flush=True)
    sels={(s,f):selectors(df,s,f) for s in ("ec","eo") for f in range(1,11)}
    DATA.update(root=root,sig=sig,df=df,selectors=sels,arrays={k:v for k,v in a.items() if k.endswith("_X")})
    start=monotonic()
    jobs=keys()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork"),
                             initializer=initialize) as pool:
        for i,d in enumerate(pool.map(fit_one,jobs)):
            if i%50==0 or i+1==len(jobs):
                print("FITS",i+1,len(jobs),round(monotonic()-start,1),flush=True)
    checks=[recover(root,k,sig) for k in jobs]
    require(len(checks)==1040,"Missing fit")
    as_json(root/"sealed.json",dict(contract=signature,sig=sig,checks=checks,
        audit=sha(root/"prechecks.csv"),elapsed=monotonic()-start))
    print("SEALED",len(checks),max(d["max_error"] for d in checks),flush=True)


if __name__=="__main__":
    run(parser().parse_args())
