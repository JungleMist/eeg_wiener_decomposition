"""Technical negative controls. CPU, frozen subject folds, no clinical covariates."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from scripts.icunet_pair.design import indices,TASKS
from scripts.icunet_pair.protocol import CH,require,as_json,sha,SEED
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.study import Population,write_tables
from scripts.icunet_pair.statistics import est
from .inventory import checked_files,parser

FOLDS=(*range(1,11),0)
# Store actual observables separately from any fit to an inferred latent event.
NAMES={"length":["seconds"],"jump_time":["jump_s"],"jump_at_end":["jump_s","seconds"],
       "max_early":["early_max_uv"],"max_pen":["pen_max_uv"],"max_cut":["cut_max_uv"],
       "max_eof":["eof_max_uv"],"lsb":["uv_per_count"],"first_cut":["cut_first_s"],
       "max_subtracted":["cut_after_uv"],"jump_strength":["jump_diff_maxch_uv"],
       "technical":["jump_s","seconds","jump_diff_maxch_uv","uv_per_count"]}


def design(args):
    s,_=checked_files(args)
    df=s[s.paired].sort_values(["pid","session","state"]).reset_index(drop=True)
    private=args.out/"private"
    receipt=json.loads((args.out/"localization.json").read_text())
    require(all(sha(private/k)==v for k,v in receipt.items()),"Changed source receipt")
    r=pd.read_csv(private/"recordings.csv").set_index("id").loc[df.id]
    c=pd.read_csv(private/"channels.csv")
    require(np.array_equal(r.sha,df.sha) and r.index.is_unique,"Wrong technical features")
    a={name:r[cols].to_numpy(np.float64) for name,cols in NAMES.items()}
    a["first_cut"]=np.nan_to_num(a["first_cut"],nan=120.)
    for tag in ("start","pen","cut","eof"):
        p=c[c.model].pivot(index="id",columns="channel",values=tag+"_uv").loc[df.id,list(CH)]
        require(tuple(p.columns)==CH and np.array_equal(p.index,df.id),"Wrong electrode mapping")
        a["peaks_"+tag]=abs(p.to_numpy(float))
    require(all(np.isfinite(v).all() for v in a.values()),"Nonfinite features")
    return df,r,a,receipt


def run(args):
    ensure_cpu()
    df,r,a,source=design(args)
    dest=args.out/"technical"
    dest.mkdir(exist_ok=True)
    scores=[];receipts=[]
    # Hold repeated visits and both states of each person together.
    for f in FOLDS:
        for t in TASKS:
            tr,te,_,y,_=indices(df,f,t)
            for k,xx in a.items():
                z=StandardScaler().fit(xx[tr])
                model=XGBClassifier(random_state=SEED,n_jobs=1,device="cpu")
                model.fit(z.transform(xx[tr]),y[tr])
                b=model.get_booster()
                cfg=json.loads(b.save_config())["learner"]["generic_param"]
                require(cfg["device"]=="cpu" and int(cfg["nthread"])==1 and b.num_boosted_rounds()==100,
                        "Unexpected training configuration")
                p=model.predict_proba(z.transform(xx[te]))[:,1]
                scores.extend((t,k,f,i,int(y[i]),float(v)) for i,v in zip(te,p,strict=True))
                receipts.append(dict(task=t,name=k,fold=f,device=cfg["device"],rounds=b.num_boosted_rounds(),
                                     train=len(tr),test=len(te),features=xx.shape[1]))
            # Fixed descriptive rules. Threshold chosen after inspecting the dataset.
            for k,x in [("time_rule",(r.jump_s<=120.1).to_numpy(float)),("earlier",-r.jump_s.to_numpy(float))]:
                scores.extend((t,k,f,i,int(y[i]),float(x[i])) for i in te)
    raw=pd.DataFrame(scores,columns=["task","name","fold","te","label","p"])
    raw.to_csv(args.out/"private/technical_predictions.csv",index=False)
    rows=[];contrasts=[]
    for split in ("dev","test"):
        pop=Population(df,split)
        sub=raw[raw.fold.isin(pop.folds)]
        for task in TASKS:
            cache={}
            for name,tab in sub[sub.task==task].groupby("name"):
                tab=tab.sort_values("te")
                require(np.array_equal(tab.te,pop.keys(task)),"Missing subjects")
                p=pop.reduce(tab.p.to_numpy(),task)
                y=np.tile([1,0],pop.n) if task=="state" else pop.y
                point,b=pop.boot.auc(p)
                require(abs(roc_auc_score(y,p.ravel())-point)<1e-10,"AUROC mismatch")
                cache[name]=(point,b)
                row=dict(**pop.metadata,task=task,probe=name,**est("auc",point,b))
                if name=="time_rule" and task!="state":
                    row.update(tp=int(((p>=.5)&(y==1)).sum()),tn=int(((p<.5)&(y==0)).sum()),
                               fp=int(((p>=.5)&(y==0)).sum()),fn=int(((p<.5)&(y==1)).sum()))
                rows.append(row)
            for left,right in [("jump_time","length"),("peaks_cut","peaks_pen"),
                               ("max_cut","max_eof"),("max_cut","max_subtracted")]:
                contrasts.append(dict(**pop.metadata,task=task,left=left,right=right,
                        **est("delta",cache[left][0]-cache[right][0],cache[left][1]-cache[right][1])))
    write_tables(dest,dict(probes=rows,contrasts=contrasts,training=receipts))
    as_json(dest/"receipt.json",dict(code=sha(__file__),source=source,fits=len(receipts),
        scores=sha(args.out/"private/technical_predictions.csv"),
        hashes={p.name:sha(p) for p in sorted(dest.glob("*.csv"))}))
    print(pd.DataFrame(rows).query("split=='test'").pivot(index="probe",columns="task",values="auc").round(4))


if __name__=="__main__":
    run(parser().parse_args())
