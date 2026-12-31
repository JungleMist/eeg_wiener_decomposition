"""Refit paired models on new inputs, and expose all frozen holdout models to the same changes."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scripts.icunet_pair.boundary import fits
from scripts.icunet_pair.protocol import ALL,require,sha,as_json
from scripts.icunet_pair.design import PRIMARY,DETAILED,TASKS,parts,indices,names_for
from scripts.icunet_pair.train import completed,path,digest
from scripts.icunet_pair.study import write_tables
from .paired import DURATIONS,BIX,checked
from .inventory import parser

CONTRASTS=[(tag,"baseline") for tag in DURATIONS if tag!="baseline"]+[
    ("drop4","keep4"),("drop8","keep8"),("drop4","post4"),("drop8","post8")]


def contract(q,tag):
    ref=q["contract"]["prior_pack"]
    if tag=="baseline":
        return digest(ref)
    return dict(**digest(q["inputs"]["features.npz"]),group=tag,script=sha(__file__),source=q["run"])


def location(args,tag):
    return args.prior/"outputs/models" if tag=="baseline" else args.out/"paired/models"/tag


def trained(args,q,tag):
    c=contract(q,tag)
    folder=location(args,tag)
    if tag!="baseline":
        stage=json.loads((folder/"sealed.json").read_text())
        require(stage["contract"]==c and stage["fits"]==231 and stage["max_error"]<1.e-4,"Incomplete paired fit")
    else:
        require(c==json.loads((folder/"contract.json").read_text()),"Original model drift")
    for f in range(11):
        for t in TASKS:
            for name in DETAILED:
                key=f,t,name,"full"
                r=completed(path(folder,key),c)
                require(r and r["job"]==list(key) and r["rounds"]==100 and r["threads"]==1
                        and r["error"]<1.e-4,"Unverified model")
    return folder,c


def model_data(pack,tag,name):
    return np.concatenate([pack[tag+"_X"][:,PRIMARY.index(k)] for k in parts(name)],axis=-1)


def expose(job):
    """Recheck old means/scales from original training subjects only. Freeze the old background."""
    import shap
    from xgboost import XGBClassifier
    from sklearn.preprocessing import StandardScaler
    args,df,task,c,pack,receipt=job
    tr,te,bg,y,transfer=indices(df,0,task)
    folder=path(location(args,"baseline"),(0,task,c,"full"))
    require(completed(folder,contract(receipt,"baseline")) is not None,"Missing frozen model")
    with np.load(folder/"held.npz",allow_pickle=False) as old:
        old={k:old[k] for k in old.files}
    require(np.array_equal(tr,old["tr"]) and np.array_equal(te,old["te"]) and
            np.array_equal(bg,old["bg"]) and list(old["cols"])==names_for(c),"Frozen design mismatch")
    x=model_data(pack,"baseline",c)
    scaler=StandardScaler().fit(x[tr])
    require(np.allclose(scaler.mean_,old["mean"],rtol=1e-12,atol=1e-14) and
            np.allclose(scaler.scale_,old["scale"],rtol=1e-12,atol=1e-14),"Frozen scaler mismatch")
    model=XGBClassifier(n_jobs=1,device="cpu")
    model.load_model(folder/"model.ubj");model.set_params(n_jobs=1,device="cpu")
    b=model.get_booster()
    device=json.loads(b.save_config())["learner"]["generic_param"]
    require(device["device"]=="cpu" and int(device["nthread"])==1 and
            b.num_boosted_rounds()==100,"Device or rounds drift")
    ex=shap.TreeExplainer(model,data=scaler.transform(x[bg]),model_output="raw",
                          feature_perturbation="interventional")
    checks=[]
    for tag in DURATIONS:
        a=model_data(pack,tag,c)
        v=scaler.transform(a[te])
        score=model.predict(v,output_margin=True)
        prob=model.predict_proba(v)[:,1]
        phi=np.asarray(ex.shap_values(v,check_additivity=True),float)
        err=abs(phi.sum(1)+float(ex.expected_value)-score).max()
        require(err<1.e-4 and np.isfinite(phi).all(),"Failed intervention SHAP")
        if tag=="baseline":
            delta=max(abs(x-old[k]).max() for x,k in ((score,"margin"),(prob,"p"),(phi,"phi")))
            require(delta<1.e-6,"Old predictions or explanations changed")
        dest=args.out/"paired"/"frozen"/tag
        dest.mkdir(parents=True,exist_ok=True)
        target=dest/(task+"_"+c+".npz")
        z=dict(te=te,y=y[te],p=prob,margin=score,phi=phi,base=float(ex.expected_value))
        if transfer is not None:
            z["px"]=model.predict_proba(scaler.transform(a[transfer]))[:,1]
        np.savez_compressed(target,**z)
        checks.append(dict(subset=tag,condition=c,task=task,err=err,baseline_error=delta,
                           device=device["device"],rounds=b.num_boosted_rounds(),sha=sha(target)))
    return checks


def run(args):
    df,a,q=checked(args)
    root=args.out/"paired"
    trained(args,q,"baseline")
    if args.stage in ("all","refit"):
        (root/"models").mkdir(exist_ok=True)
        for tag in DURATIONS:
            if tag=="baseline":continue
            # Non-study branches cannot be used inadvertently: they are NaN.
            x=np.full((len(df),len(ALL),333),np.nan,np.float32)
            x[:,BIX]=a[tag+"_X"]
            fits(df,x,location(args,tag),contract(q,tag),args.workers)
            trained(args,q,tag)
    if args.stage in ("all","freeze"):
        arrays={k:v for k,v in a.items() if k.endswith("_X")}
        items=[(args,df,t,c,arrays,q) for t in TASKS for c in DETAILED]
        with ProcessPoolExecutor(max_workers=min(4,args.workers)) as pool:
            table=[r for rows in pool.map(expose,items) for r in rows]
        write_tables(root,dict(frozen_checks=table))
        as_json(root/"frozen.json",dict(frozen_models=len(items),checks=sha(root/"frozen_checks.csv"),
                prior=q["contract"]["prior_pack"],run=q["run"],code=sha(__file__)))
        print("FROZEN",len(items),len(table),max(z["err"] for z in table),flush=True)


if __name__=="__main__":
    p=parser()
    p.add_argument("--stage",choices=["refit","freeze","all"],default="all")
    run(p.parse_args())
