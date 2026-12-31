"""Pair both interventions on exactly the same development and holdout people."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.icunet_pair.protocol import CH,NAMES,order_check,sha,require,as_json
from scripts.icunet_pair.statistics import est
from scripts.icunet_pair.study import write_tables
from . import factorial as study, factorial_fit as fit, masked_fit as base
from . import conditional,cohort,importance
from .inventory import parser

PG,PF,RG,RF=study.CELLS
EFFECTS=(("timing_at_grid",PG,RG),("timing_float",PF,RF),
         ("grid_with_timing",PG,PF),("grid_without_timing",RG,RF),("joint",PG,RF))
TIME=((0,108),(108,112),(112,116),(116,120))


def read_folds(root,sig,profile,train,rows):
    """Keep per-window probabilities and signed logits before within-person averaging."""
    n=len(rows["index"])
    arms=fit.observed(train)
    outputs={tag:dict(p=np.zeros(n),margin=np.zeros(n),signed=np.zeros((529,333)),
                      mass=np.zeros((529,333))) for tag in arms}
    counts=np.zeros(n,int)
    for f in range(1,6):
        job=profile,f,train
        base.verify(root,job,sig)
        tr,te=rows["splits"][f]
        ix=rows["index"][te]
        counts[te]+=1
        with np.load(base.directory(root,job)/"outputs.npz",allow_pickle=False) as a:
            order_check(a["names"],NAMES);order_check(a["ch"],CH)
            require(np.array_equal(a["tr"],tr) and np.array_equal(a["te"],te)
                    and np.array_equal(a["visit"],ix) and np.array_equal(a["y"],rows["y"][te])
                    and np.array_equal(a["position"],rows["position"][te]) and
                    np.array_equal(a["training_weights"],base.fold_weights(rows["w"],tr)),
                    "Incompatible model evaluation set")
            for tag in arms:
                p=a[tag+"_p"].astype(float)
                log=a[tag+"_margin"].astype(float)
                phi=a[tag+"_phi"].astype(float)
                bias=float(a[tag+"_base"])
                require(phi.shape==(len(te),333) and np.max(abs(phi.sum(1)+bias-log))<1.e-4 and
                        np.allclose(p,expit(log),atol=1.e-6),"Attribution residual error")
                out=outputs[tag]
                out["p"][te]+=p
                out["margin"][te]+=log
                np.add.at(out["signed"],ix,phi)
                np.add.at(out["mass"],ix,abs(phi))
    return outputs,counts


def weighted_windows(x,visits,n=529):
    """For a selected time block, excluded windows count zero against the full denominator."""
    den=np.bincount(visits,minlength=n)
    require((den>0).all() and den.shape==(n,) and np.shape(x)==np.shape(visits),
           "Missing recording support")
    return np.bincount(visits,weights=x,minlength=n)/den


def interactions(v):
    """Difference in the response contrast between the historical grid and float."""
    a=(v[PG]-v[RG])-(v[PF]-v[RF])
    b=(v[PG]-v[PF])-(v[RG]-v[RF])
    require(np.allclose(a,b,atol=1.e-10,rtol=0),"Inconsistent factorial contrast")
    return a


def analyze(d,v,root,rows,sig,profile):
    idx=rows["index"]
    pos=rows["position"]
    f=d.copy()
    f["fold"]=f.cv
    reps=np.where(d.cv.to_numpy()==0,5,1)
    den=reps*v["keep"].sum(1)
    populations=[cohort.Cohort(f.drop(columns=["jump_s"]),"ec",split) for split in ("dev","test")]
    tables={k:[] for k in ("metrics","matched","importance","effects","interactions","timeline","signed")}
    results={};samples={};private={}
    for trained in study.CELLS:
        output,count=read_folds(root,sig,profile,trained,rows)
        require(np.array_equal(count,reps[idx]),"Wrong multiplicity per window")
        for tag,z in output.items():
            windows=z["p"]/count
            if trained==PG:samples[tag]=windows
            by_record=weighted_windows(windows,idx)
            margins=weighted_windows(z["margin"]/count,idx)
            for w in populations:
                ix=w.index
                u=conditional.table(f.loc[ix])
                pr=w.avg(by_record[ix]);score=w.avg(margins[ix])
                signed=w.avg(z["signed"][ix]/den[ix,None])
                mag=w.avg(z["mass"][ix]/den[ix,None])
                m,loss,b=w.empirical(pr)
                results[trained,tag,w.split]=(m,loss,b,pr,score,signed)
                meta=dict(profile=profile,split=w.split,trained=trained,observed=tag)
                a,pairs=conditional.diagnosis(u,pr,meta)
                error=abs(a["actual"]-m["auc"])
                require(np.array_equal(u.index,w.ids) and error<1.e-10 and
                       a["n"]==w.n and a["early"]+a["late"]+a["mdd"]==w.n,
                       "Independent pair comparisons disagree")
                tables["metrics"].append({**a,**m,"error":error,"mdd_mean":pr[w.y==1].mean(),
                                           "control_mean":pr[w.y==0].mean()})
                tables["matched"].extend(pairs)
                block,_=importance.masses(mag,[tag])
                tables["importance"].append({**meta,**block})
                private["_".join((profile,w.split,trained,tag))]=pr
    for w in populations:
        info=dict(profile=profile,split=w.split,n=w.n,control=int((w.y==0).sum()),mdd=int(w.y.sum()))
        for mode in ("refit","frozen"):
            source={tag:results[tag if mode=="refit" else PG,tag,w.split] for tag in study.CELLS}
            meta=dict(**info,mode=mode)
            for effect,left,right in EFFECTS:
                a,b=source[left],source[right]
                dp=a[3]-b[3]
                identifiers=dict(**meta,effect=effect,left=left,right=right)
                tables["effects"].append(dict(**identifiers,**cohort.diff(a[:4],b[:4]),
                        **w.boot.mean("d_probability",dp),mdd_mean=dp[w.y==1].mean(),
                        control_mean=dp[w.y==0].mean(),up=int((dp>0).sum()),down=int((dp<0).sum()),
                        up_cross=int(((a[3]>=.5)&(b[3]<.5)).sum()),
                        down_cross=int(((a[3]<.5)&(b[3]>=.5)).sum())))
                if mode=="frozen":
                    h=a[5]-b[5]
                    log=a[4]-b[4]
                    require(np.max(abs(h.sum(1)-log))<2.e-4,"Incompatible SHAP baseline")
                    r=dict(**identifiers,**w.boot.mean("d_margin",log))
                    for name,select in importance.MASKS.items():
                        r.update(w.boot.mean(name,h[:,select].sum(1)))
                    tables["signed"].append(r)
                    change=samples[left]-samples[right]
                    acc=np.zeros(w.n);magnitude=np.zeros(w.n)
                    for lo,hi in TIME:
                        use=(pos*4>=lo)&(pos*4<hi)
                        valid=use&np.isin(idx,w.index)
                        x=w.avg(weighted_windows(np.where(use,change,0.),idx)[w.index])
                        z=w.avg(weighted_windows(np.where(use,abs(change),0.),idx)[w.index])
                        acc+=x;magnitude+=z
                        tables["timeline"].append(dict(**identifiers,start=lo,end=hi,
                             used=int(valid.sum()),available=np.unique(w.code[
                             np.isin(w.index,idx[valid])]).size,**w.boot.mean("d_p",x),
                             **w.boot.mean("mean_abs_window_contribution",z),
                             mdd_average=x[w.y==1].mean(),control_average=x[w.y==0].mean()))
                    require(np.allclose(acc,dp,atol=1.e-12) and
                       np.all(magnitude+1.e-12>=abs(dp)),"Invalid temporal decomposition")
            value=interactions({k:o[0]["auc"] for k,o in source.items()})
            boot=interactions({k:o[2] for k,o in source.items()})
            change=interactions({k:o[3] for k,o in source.items()})
            tables["interactions"].append(dict(**meta,**est("auc_interaction",value,boot),
                                               **w.boot.mean("p_interaction",change)))
    return tables,private


def run(args):
    d,v,rows,key,info,spec,qc=fit.prepare(args)
    root=args.out/"factorial/models"
    q=json.loads((root/"sealed.json").read_text())
    require(q["sig"]==key and q["meta"]==info and
            q["receipts"]==[base.verify(root,k,key) for k in fit.JOBS],"Damaged fit series")
    result={};private={}
    for profile in base.SETTINGS:
        t,z=analyze(d,v,root,rows,key,profile)
        private.update(z)
        for name,records in t.items():
            result.setdefault(name,[]).extend(records)
        print("VERIFIED",profile,len(t["metrics"]),len(t["effects"]),flush=True)
    np.savez_compressed(root/"ensemble.npz",**private)
    cases=[]
    for j,name in enumerate(("present","removed")):
        status=v["diag"][:,j,0]
        for fold,s in d.groupby("cv"):
            sel=s.index
            r=status[sel]
            cases.append(dict(fold=fold,condition=name,records=len(s),people=s.pid.nunique(),
                   retained=v["keep"][sel].sum(),at_end=v["keep"][sel,-1].sum(),
                   strong=int(s.strong.sum()),target_count=r.size,executed=r.size*4//22,
                   retried=int((r==2).sum()),below=int((r==1).sum()),processed=int((r==0).sum()),
                   changed_codes=int(v["changed"][sel].sum()) if j==0 else 0,
                   outside=int(v["overflow"][sel,j].sum()),outside_records=int((v["overflow"][sel,j]>0).sum())))
    checks=[dict(profile=r["key"][0],fold=r["key"][1],trained=r["key"][2],device=r["device"],
                 threads=r["threads"],rounds=r["rounds"],error=r["err"],trained_windows=r["n_train"],
                 evaluated_windows=r["n_eval"],model=r["hashes"]["model.ubj"],outputs=r["hashes"]["outputs.npz"])
            for r in q["receipts"]]
    target=args.out/"crossed"
    write_tables(target,{**result,"coverage":qc,"checks":checks,"audit":cases})
    as_json(target/"receipt.json",dict(code=sha(__file__),study=key,inputs=info,
        subjects=488,visits=len(d),windows=len(rows["index"]),models=len(checks),
        individual=sha(root/"ensemble.npz"),clusters=5000,summary_rows=len(result["metrics"]),
        max_abs_auc=max(z["error"] for z in result["metrics"]),max_error=max(z["error"] for z in checks),
        mask=sha(args.out/"private/masked_independent.json"),diagnostics=sum(x["target_count"] for x in cases),
        hashes={p.name:sha(p) for p in target.glob("*.csv")}))
    print("SEALED",len(checks),len(result["metrics"]),len(result["timeline"]))


if __name__=="__main__":
    run(parser().parse_args())
