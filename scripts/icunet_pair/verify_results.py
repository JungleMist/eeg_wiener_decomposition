"""Independent recomputation of the reported primary endpoints and prediction metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, balanced_accuracy_score
from scipy.stats import wilcoxon

from .design import TASKS,CONDITIONS,PRIMARY,DETAILED
from .periods import read_corrected
from .protocol import ALL,require,sha,as_json
from .train import path


def check_artifacts(directory,seal,field):
    metadata=json.loads((directory/seal).read_text())
    for file,expected in metadata[field].items():
        require(sha(directory/file)==expected,"Changed published statistic "+file)
    return metadata


def read_model_rows(root,df,folds,task,c):
    pieces=[]
    devices=[]
    for f in folds:
        model=path(root,(f,task,c,"full"))
        receipt=json.loads((model/"complete.json").read_text())
        params=json.loads((model/"learner.json").read_text())["generic_param"]
        devices.append(params["device"])
        require(receipt["job"]==[f,task,c,"full"] and params["device"]=="cpu" and
                int(params["nthread"])==1 and receipt["rounds"]==100,"Training device mismatch")
        for filename,h in receipt["hashes"].items():
            require(sha(model/filename)==h,"Changed individual fit")
        with np.load(model/"held.npz",allow_pickle=False) as z:
            m=df.iloc[z["te"]][["pid","pair","state","fold","diagnosis"]].copy()
            require(set(m.pid).isdisjoint(set(df.pid[z["tr"]])) and
                    set(m.pid).isdisjoint(set(df.pid[z["bg"]])) and m.fold.eq(f).all(),
                    "Seen evaluation participants")
            require(np.array_equal(z["y"],m.state.eq("ec") if task=="state" else m.diagnosis),
                    "Sign or label mismatch")
            selected=np.array([name.split("/")[-1] in ("O1_alpha_power","O2_alpha_power")
                               for name in z["cols"]])
            require(selected.sum()==len(selected)//333*2,"Wrong occipital attribution")
            m["pred"]=z["p"].astype(float)
            m["phi"]=z["phi"][:,selected].sum(1)
            m["first"]=abs(z["phi"][:,:333]).sum(1)
            m["magnitude"]=abs(z["phi"]).sum(1)
            if task!="state":
                require(np.array_equal(df.pair[z["other"]].to_numpy(),m.pair.to_numpy()),
                        "Shifted cross-state rows")
                m["transfer"]=z["px"].astype(float)
        pieces.append(m)
    merged=pd.concat(pieces)
    require(merged.index.is_unique and merged.groupby("pid").fold.nunique().max()==1,"Duplicates")
    return merged,len(devices)


def exact_stats(rows,t):
    b=rows.groupby(["pid","state"],sort=True).mean(numeric_only=True)
    p=b.pred.to_numpy()
    target=b.index.get_level_values("state")=="ec" if t=="state" else b.diagnosis.to_numpy()
    metric=dict(auc=roc_auc_score(target,p),loss=log_loss(target,p),
                bacc=balanced_accuracy_score(target,p>=.5),share=b["first"].sum()/b.magnitude.sum())
    contrast=None
    if t=="state":
        wide=b.pred.unstack()
        metric["paired"]=((wide.ec>wide.eo)+.5*(wide.ec==wide.eo)).mean()
        v=b.phi.unstack()
        contrast=v.ec-v.eo
        metric["signed_occ"]=contrast.mean()
    else:
        metric["cross_auc"]=roc_auc_score(target,b.transfer)
        metric["cross_loss"]=log_loss(target,b.transfer)
        metric["signed_occ"]=b.phi[b.diagnosis==1].mean()-b.phi[b.diagnosis==0].mean()
    return metric,contrast


def independently_recover_signals(df,arr,subset):
    p=(arr["occ"][:,ALL.index(subset),:].sum(axis=-1)/30.)
    ratios=df[["pid","session","state"]].assign(power=p).pivot(
        index=["pid","session"],columns="state",values="power")
    r=10*(np.log10(ratios.ec)-np.log10(ratios.eo))
    return r.groupby("pid").mean()


def main(args):
    root=args.root
    outs=root/"outputs"
    folder=outs/"summary"
    receipt=check_artifacts(folder,"complete.json","files")
    probe=check_artifacts(outs/"probe_summary","probe_receipt.json","hashes")
    reads=check_artifacts(outs/"readout","readout.json","hashes")
    df,a,h=read_corrected(root)
    require(receipt["pack"]==probe["base"]==reads["pack"]==h and receipt["n_fits"]==3350 and
            reads["models"]==21 and probe["quality"]["count"]==784,"Mismatch between analyses")
    tables={}
    for k in ("performance","banks","attribution","primary","signal"):
        tables[k]=pd.read_csv(folder/(k+".csv"))
    metrics=tables["performance"].query('sample=="standard" and run=="full"').set_index(
             ["split","task","condition"])
    banks=tables["banks"].query("order==0").set_index(["split","task","condition"])
    attr=tables["attribution"].set_index(["split","task","condition"])
    primary=tables["primary"].set_index(["split","condition","endpoint"])
    direct=tables["signal"].set_index(["split","condition"])
    details=[]
    fitted=0
    for split,folds in [("dev",range(1,11)),("test",[0])]:
        for t in TASKS:
            for c in CONDITIONS:
                sub=(split,t,c)
                z,count=read_model_rows(outs/"models",df,folds,t,c)
                fitted+=count
                v,diff=exact_stats(z,t)
                for name,value in v.items():
                    if name=="share":
                        expected=banks.loc[sub,"share"]
                    elif name=="signed_occ":
                        expected=attr.loc[sub,name]
                    else:
                        expected=metrics.loc[sub,name]
                    details.append((*sub,name,value,expected))
                if t=="state" and c in PRIMARY:
                    measured=independently_recover_signals(df,a,c).loc[diff.index]
                    for key,vals in [("direct_db",measured),("signed_occ",diff)]:
                        row=primary.loc[(split,c,key)]
                        p=(1. if np.all(vals==0) else wilcoxon(vals.to_numpy(),
                                 zero_method="wilcox",method="asymptotic").pvalue)
                        details.append((*sub,key+"_p",p,row.p))
                        details.append((*sub,key+"_mean",vals.mean(),row.effect))
                        require((vals>0).sum()==row.positive,"Direction changed")
                    details.append((*sub,"alpha_signal",measured.mean(),direct.loc[(split,c),"db"]))
        print("AUDITED",split,len(details),fitted,flush=True)
    data=pd.DataFrame(details,columns=["split","task","condition","stat","recomputed","reported"])
    data["error"]=abs(data.recomputed-data.reported)
    require(fitted==660 and data.error.notna().all() and data.error.max()<1e-8,
            "Independent reproduction failed\n"+data.nlargest(6,"error").to_string(index=False))
    ref=outs/"verification"
    ref.mkdir(exist_ok=True)
    data.to_csv(ref/"checks.csv",index=False)
    result=dict(pack=h,script=sha(__file__),full_models=fitted,checks=len(data),
                max_error=float(data.error.max()),verification=sha(ref/"checks.csv"),
                main=sha(folder/"complete.json"),increments=sha(outs/"probe_summary/probe_receipt.json"),
                readout=sha(outs/"readout/readout.json"))
    as_json(ref/"verification.json",result)
    print("VERIFIED",result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    main(cli.parse_args())
