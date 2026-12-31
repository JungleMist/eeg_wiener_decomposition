"""Join only the prediction rows belonging to paired, unseen participants."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

from .design import indices, names_for
from .protocol import require, sha
from .statistics import Bootstrap,reduce_mean
from .train import path, layout


class Population:
    def __init__(self,df,split):
        self.split=split
        self.folds=tuple(range(1,11)) if split=="dev" else (0,)
        require(split in ("dev","test"),"Unsupported split")
        d=df[df.fold.isin(self.folds)]
        self.all=d.index.to_numpy()
        self.ec=d.index[d.state=="ec"].to_numpy()
        self.eo=d.index[d.state=="eo"].to_numpy()
        self.v=df.loc[self.ec].reset_index(drop=True)
        require(np.array_equal(df.pair[self.ec].to_numpy(),df.pair[self.eo].to_numpy())
                and np.array_equal(self.ec+1,self.eo) and np.array_equal(self.all[::2],self.ec),
                "State visit mismatch")
        self.ids,self.code=np.unique(self.v.pid,return_inverse=True)
        self.n=len(self.ids)
        self.y=self.avg(self.v.diagnosis).astype(np.int8)
        self.fold=self.avg(self.v.fold).astype(int)
        self.first=~self.v.pid.duplicated().to_numpy()
        self.boot=Bootstrap(self.y)
        self.split_ids={}
        self.metadata=dict(split=split,n=self.n,pairs=len(self.ec))
        require(len(self.y)==(391 if split=="dev" else 98) and self.first.sum()==self.n,
                "Person count changed")

    def avg(self,v):
        return reduce_mean(v,self.code,self.n)

    def keys(self,task):
        if task=="state":
            return self.all
        return self.ec if task=="ec" else self.eo

    def reduce(self,v,task):
        if task=="state":
            return self.avg(np.stack([v[::2],v[1::2]],axis=1))
        return self.avg(v)

    def average_delta(self,z):
        return self.avg(z[self.ec]-z[self.eo])

    def alpha(self,z):
        u,v=z[self.ec],z[self.eo]
        require(np.min(u)>0 and np.min(v)>0,"Undefined paired log-ratio")
        return self.avg(10.*np.log10(u/v))

    def read(self,dest,df,task,c,run="full"):
        full=run in ("full","swap") or run.startswith("perm")
        keylist=["te","y","p","margin"]+(["phi"] if full else [])
        if task!="state":
            keylist+=["px"]
        z={k:[] for k in keylist}
        for fold in self.folds:
            loc=path(dest,(fold,task,c,run))
            if (fold,task) not in self.split_ids:
                self.split_ids[(fold,task)]=indices(df,fold,task)
            tr,te,bg,y,other=self.split_ids[(fold,task)]
            with np.load(loc/"held.npz",allow_pickle=False) as data:
                sel=data["sel"]
                require(np.array_equal(data["te"],te) and np.array_equal(sel,layout(c,run)),
                        "Evaluation or column order drift")
                if task!="state":
                    require(np.array_equal(data["other"],other),"Misaligned transfer")
                if not run.startswith("perm"):
                    require(np.array_equal(data["y"],y[te]),"Unexpected label")
                    if full:
                        require(np.array_equal(tr,data["tr"]) and
                                np.array_equal(data["cols"],np.array(names_for(c))[sel]),
                                "Column names/train indices changed")
                for k in keylist:
                    a=data[k]
                    if k=="phi":
                        require(np.array_equal(data["bg"],bg) and np.max(
                            abs(a.sum(1)+float(data["base"])-data["margin"]))<1e-4,
                            "Incorrect background or failed SHAP additivity")
                        a=a[:,np.argsort(sel)]  # Compare swapped models in the original order.
                    z[k].append(a)
        order=np.argsort(np.concatenate(z["te"]))
        z={k:np.concatenate(a)[order] for k,a in z.items()}
        require(np.array_equal(z["te"],self.keys(task)) and
                np.allclose(expit(z["margin"]),z["p"],atol=1e-6),"Incomplete held-out outputs")
        return z


def trajectory_corr(x,y):
    """Vectorized per-recording Spearman correlation across successive 4-s epochs."""
    a=rankdata(x,axis=-1)
    b=rankdata(y,axis=-1)
    a-=a.mean(axis=-1,keepdims=True)
    b-=b.mean(axis=-1,keepdims=True)
    d=np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
    require(np.min(d)>0,"Flat power trajectory")
    return (a*b).sum(axis=-1)/d


def read_formats(root,df,digest):
    folder=root/"outputs/audit"
    ex=json.loads((folder/"export.json").read_text())
    require(ex["digest"]==digest and ex["sha"]==sha(folder/"export.csv") and
            all(not v["cross_person"] and not v["cross_state"] for v in ex["duplicates"].values()),
            "Provenance failed")
    return pd.read_csv(folder/"export.csv").set_index("id").loc[df.id].reset_index()


def summarize(series):
    return {"mean":np.mean(series),"median":np.median(series),"min":np.min(series),
            "max":np.max(series)}


def write_tables(dest,tabs):
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    for k,a in tabs.items():
        tab=a if isinstance(a,pd.DataFrame) else pd.DataFrame(a)
        tab.to_csv(dest/(k+".csv"),index=False,float_format="%.12g")
