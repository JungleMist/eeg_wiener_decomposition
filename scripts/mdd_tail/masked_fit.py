"""5-fold early 4 s window models, historical parameters plus default-parameter sensitivity."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
from time import monotonic

import numpy as np
from scipy.special import expit
from scripts.icunet_pair.protocol import require,sha,as_json,CH,NAMES
from . import masked

SETTINGS=("historical","default")
TRAIN=("raw","archived","float","early","middle")
EXPOSE=tuple(i for i in masked.PRED if i!="raw")
RUNS=[(k,f,arm) for f in range(1,6) for k in SETTINGS for arm in TRAIN]
CACHE={}


def contract(q):
    spec=dict(source=q["sig"],artifacts=q["files"],fit=sha(__file__),scales=EXPOSE,
              libs={k:version(k) for k in ("shap","xgboost","numpy","scipy","scikit-learn")})
    return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()


def build(d,a):
    n=a["usable"].sum(1)
    i=np.repeat(np.arange(len(d)),n)
    people,session=np.unique(d.pid,return_inverse=True)
    weight=1/(n[i]*np.bincount(session)[session[i]])
    require(np.allclose(np.bincount(session[i],weight),1.) and len(people)==488 and
           np.array_equal(i,np.where(a["usable"])[0]),"Unequal subject weights")
    weights=weight/weight.mean()
    labels=d.diagnosis.to_numpy(int)[i]
    f=d.cv.to_numpy(int)[i]
    require(len(i)==len(a["X"]) and set(f)==set(range(6)) and
            a["X"].shape==(len(i),len(masked.PRED),len(NAMES)),"Predictor alignment failure")
    result={}
    for fold in range(1,6):
        tr=np.where((f!=0)&(f!=fold))[0]
        te=np.where((f==0)|(f==fold))[0]
        require(not set(session[i[tr]])&set(session[i[te]]) and len(tr)+len(te)==len(i)
                and len(np.unique(session[i[f==0]]))==98,"Contaminated fold")
        result[fold]=(tr,te)
    return result,i,weights,labels


def directory(root,key):
    profile,fold,name=key
    return root/profile/("f%d"%fold)/name


def fold_weights(weights,train):
    """Match the second normalization in the historical five-fold training loop."""
    w=weights[train]
    require(np.isfinite(w).all() and (w>0).all(),"Invalid training weights")
    return w/w.mean()


def verify(root,key,sig):
    folder=directory(root,key)
    q=json.loads((folder/"receipt.json").read_text())
    require(q["key"]==list(key) and q["sig"]==sig and q["device"]=="cpu" and q["threads"]==1 and
            q["rounds"]==(300 if key[0]=="historical" else 100) and q["err"]<1e-4 and
            q["hashes"]=={k:sha(folder/k) for k in ("model.ubj","outputs.npz")},"Stale fit")
    return q


def start():
    import shap
    from xgboost import XGBClassifier
    CACHE.update(clf=XGBClassifier,shap=shap)


def fit(key):
    profile,fold,tag=key
    path=directory(CACHE["root"],key)
    path.mkdir(parents=True,exist_ok=True)
    if (path/"receipt.json").exists():
        return verify(CACHE["root"],key,CACHE["sig"])
    tr,te=CACHE["splits"][fold]
    y=CACHE["y"]
    params=dict(CACHE["params"]) if profile=="historical" else dict(random_state=42)
    params.update(n_jobs=1,device="cpu")
    model=CACHE["clf"](**params)
    x=CACHE["X"]
    fit_weight=fold_weights(CACHE["w"],tr)
    model.fit(x[tr,masked.PRED.index(tag)],y[tr],sample_weight=fit_weight)
    b=model.get_booster()
    cfg=json.loads(b.save_config())["learner"]
    require(cfg["generic_param"]["device"]=="cpu" and int(cfg["generic_param"]["nthread"])==1 and
            b.num_boosted_rounds()==(300 if profile=="historical" else 100)
            and cfg["objective"]["name"]=="binary:logistic","Wrong model")
    explanation=CACHE["shap"].TreeExplainer(b)
    require(explanation.feature_perturbation=="tree_path_dependent","Unexpected SHAP reference")
    saved=dict(key=key,names=NAMES,ch=CH,tr=tr,te=te,y=y[te],training_weights=fit_weight)
    err=0.
    for variant in (EXPOSE if tag=="archived" else (tag,)):
        z=x[te,masked.PRED.index(variant)]
        probability=model.predict_proba(z)[:,1]
        margin=model.predict(z,output_margin=True)
        phi=np.asarray(explanation.shap_values(z,check_additivity=True))
        base=float(explanation.expected_value)
        dev=abs(phi.sum(1,dtype=float)+base-margin).max()
        require(dev<1.e-4 and np.isfinite(phi).all() and phi.shape==(len(te),333)
                and np.allclose(expit(margin),probability,atol=1.e-6),"Invalid SHAP decomposition")
        saved.update({variant+"_"+k:v for k,v in dict(p=probability,margin=margin,phi=phi,base=base).items()})
        err=max(err,float(dev))
    model.save_model(path/"model.ubj")
    np.savez_compressed(path/"outputs.npz",**saved)
    as_json(path/"receipt.json",dict(key=list(key),sig=CACHE["sig"],rounds=b.num_boosted_rounds(),
        device="cpu",threads=1,err=err,n_train=len(tr),n_eval=len(te),
        hashes={k:sha(path/k) for k in ("outputs.npz","model.ubj")}))
    return verify(CACHE["root"],key,CACHE["sig"])


def run(args):
    require(args.server and not args.prepare and not args.smoke,"Full CPU run only")
    d,a,q,coverage=masked.checked(args)
    splits,i,w,y=build(d,a)
    path=args.out/"masked/models"
    path.mkdir(exist_ok=True)
    spec=contract(q)
    CACHE.update(root=path,X=a["X"],y=y,w=w,splits=splits,sig=spec,params=q["spec"]["params"])
    t=monotonic()
    print("INPUTS",len(i),len(d),d.pid.nunique(),len(coverage),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=start,mp_context=mp.get_context("fork")) as pool:
        for count,result in enumerate(pool.map(fit,RUNS),1):
            if count==1 or count%5==0: print("CHECKED",count,len(RUNS),round(monotonic()-t,1),flush=True)
    checks=[verify(path,k,spec) for k in RUNS]
    as_json(path/"sealed.json",dict(contract=spec,checks=checks))
    print("COMPLETE",len(checks),max(q["err"] for q in checks))


if __name__=="__main__":
    run(masked.cli().parse_args())
