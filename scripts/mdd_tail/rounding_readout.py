"""Check the fixed EC quantization intervention down to individual columns.

Uses only frozen outputs and sealed feature inputs on the server. No new models.
The familywise bands are descriptive bootstrap intervals within a single contrast.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from scripts.icunet_pair.design import COLUMNS
from scripts.icunet_pair.protocol import NAMES, sha, as_json, require, order_check, group_check
from scripts.icunet_pair.statistics import reduce_mean
from scripts.icunet_pair.study import write_tables
from . import masked, masked_fit, masked_stats, conditional, cohort

PAIRS=(("coarse","fine"),("middle","fine"),("archived","float"),
       ("archived","early"),("archived","centered"))


def simultaneous(values, weights):
    """Paired mean shifts. One max-absolute standardized deviation over all active columns."""
    x=np.asarray(values,dtype=float)
    w=np.asarray(weights,dtype=float)
    require(x.ndim==w.ndim==2 and len(x)==w.shape[1] and len(x)>1 and np.isfinite(x).all()
            and np.isfinite(w).all() and (w>=0).all() and np.allclose(w.sum(axis=1),1),
            "Invalid family or paired weights")
    point=x.mean(axis=0)
    dist=w@(x-point)
    sd=dist.std(axis=0,ddof=1)
    scale=np.max(abs(x),axis=0)
    active=(np.ptp(x,axis=0)>0)&(sd>1.e-12*scale)
    crit=np.quantile(np.max(abs(dist[:,active]/sd[active]),axis=1),.95) if active.any() else 0.
    width=np.where(active,crit*sd,np.nan)
    return point,point-width,point+width,active,crit


def profile_table(pop, left_phi, right_phi, left_x, right_x, tag):
    """Do not sum overlapping feature masks or signed and unsigned contributions."""
    order_check([col[0] for col in COLUMNS], NAMES)
    delta=left_phi-right_phi
    require(delta.shape==left_x.shape==right_x.shape==(pop.n,len(NAMES)), "Bad dimension")
    results={}
    for name,v in (("phi",delta),("x",left_x-right_x)):
        mid,low,high,active,crit=simultaneous(v,pop.boot.w)
        results.update({name:mid,name+"_lo":low,name+"_hi":high,name+"_active":active,
                        name+"_critical":np.repeat(crit,len(NAMES)),
                        name+"_up":(v>0).sum(0),name+"_down":(v<0).sum(0)})
    results.update(x_left=left_x.mean(0),x_right=right_x.mean(0),
                   phi_left=left_phi.mean(0),phi_right=right_phi.mean(0))
    rows=[]
    families=defaultdict(list)
    for i,(name,fam,band,leads) in enumerate(COLUMNS):
        rows.append(dict(**tag,feature=name,family=fam,band=band,leads=" ".join(leads),
                         **{k:z[i] for k,z in results.items()}))
        families[fam].append(i)
    groups=[]
    for name,cols in families.items():
        change=delta[:,cols].sum(1)
        groups.append(dict(**tag,family=name,columns=len(cols),**pop.boot.mean("phi",change)))
    require(np.isclose(sum(k["phi"] for k in groups),delta.sum(1).mean()),"Incomplete partition")
    return rows,groups


def protected(u,d):
    """Require every native sample of every early visit to fit the candidate signed range."""
    fields=["centered",*masked.LEVELS]
    wide=u["wide"]
    require(wide.shape==(len(d),len(fields)) and (wide>=0).all(),"Invalid overflow ledger")
    return {k:(wide[:,j]==0) for j,k in enumerate(fields)}


def subject_measures(d,u,pop,observed,target,base):
    rows=pop.index
    x=reduce_mean(u["X"][:,masked.PRED.index(observed)],base,len(d))
    return dict(x=pop.avg(x[rows]),p=pop.avg(target["p"][rows]/target["count"][rows]),
                logit=pop.avg(target["logit"][rows]/target["count"][rows]),
                phi=pop.avg(target["signed"][rows]/target["count"][rows,None]))


def run(args):
    require(args.server and not args.smoke and not args.prepare, "Only completed masked trial allowed")
    d,u,q,coverage=masked.checked(args)
    require(group_check()["targets"]==22 and not coverage.query("stage=='model'").whole_channel.sum()
            and (coverage.query("stage=='model'").nonflat==coverage.query("stage=='model'").denominator).all(),
            "Bad model channel coverage")
    z=args.out/"controls"
    base=conditional.check(z)
    directory=args.out/"masked/models"
    require(base["source"]==q["sig"] and base["computation"]==sha(masked_stats.__file__)
            and base["fit"]==sha(masked_fit.__file__) and base["code"]==sha(masked.__file__),
            "Committed code mismatch")
    source=args.out/"masked/scores.npz"
    require(base["values"]==sha(source),"Subject check altered")
    margins=pd.read_csv(z/"shifts.csv").set_index(["profile","split","left","right"])
    ref=pd.read_csv(z/"contrasts.csv").query("mode=='fixed'").set_index(margins.index.names)
    valid=protected(u,d)
    cohort_data=d.drop(columns=["jump_s"]).assign(fold=d.cv)
    sig=masked_fit.contract(q)
    check=json.loads((directory/"sealed.json").read_text())
    require(check["contract"]==sig,"Fit or library change")
    folds,idx,w,y=masked_fit.build(d,u)
    target=u["usable"].sum(axis=1)*np.where(d.cv==0,5,1)
    profiles=[];groups=[];controls=[];totals=[]
    with np.load(source,allow_pickle=False) as previous:
        for spec in masked_fit.SETTINGS:
            results=masked_stats.load_rows(directory,spec,"archived",sig,d,idx,folds,w,y)
            require(all(np.array_equal(obj["count"],target) for obj in results.values()),"Missing observations")
            for name in ("dev","test"):
                pop=cohort.Cohort(cohort_data,"ec",name)
                values={}
                for arm,obj in results.items():
                    v=subject_measures(d,u,pop,arm,obj,idx)
                    require(np.array_equal(v["p"],previous["_".join([spec,name,"archived",arm])]),
                            "Participant mean changed")
                    values[arm]=v
                for a,b in PAIRS:
                    key=(spec,name,a,b)
                    l,r=values[a],values[b]
                    prefix=dict(profile=spec,split=name,left=a,right=b,n=pop.n)
                    dp=l["p"]-r["p"]
                    dlog=l["logit"]-r["logit"]
                    error=abs((l["phi"]-r["phi"]).sum(axis=1)-dlog).max()
                    require(error<2.e-4 and abs(margins.at[key,"logit"]-dlog.mean())<1.e-9
                            and abs(ref.at[key,"delta_p"]-dp.mean())<1.e-9,"Logit or probability drift")
                    rows,fam=profile_table(pop,l["phi"],r["phi"],l["x"],r["x"],prefix)
                    profiles.extend(rows);groups.extend(fam)
                    require(abs(next(x for x in fam if x["family"]=="coh")["phi"]
                                -margins.at[key,"coh"])<1.e-9,"Coherence group mismatch")
                    totals.append(dict(**prefix,max_sum_error=error,delta_p=dp.mean(),logit=dlog.mean(),
                                       dynamic=sum(int(row["phi_active"]) for row in rows)))
                    if a in valid and b in valid:
                        # Exclude the complete participant if even one visit could overflow.
                        eligible=pop.avg((valid[a]&valid[b])[pop.index].astype(float))==1.
                        require(eligible.sum()>2,"Uninformative in-range subset")
                        controls.append(dict(**prefix,retained=eligible.sum(),mdd=pop.y[eligible].sum(),
                            up=(dp[eligible]>0).sum(),down=(dp[eligible]<0).sum(),
                            delta_p=dp[eligible].mean(),delta_logit=dlog[eligible].mean(),
                            flip_up=((l["p"]>=.5)&(r["p"]<.5)&eligible).sum(),
                            flip_down=((l["p"]<.5)&(r["p"]>=.5)&eligible).sum()))
                print("CHECKED",spec,name,pop.n)
    dest=args.out/"robustness"
    write_tables(dest,dict(columns=profiles,families=groups,range_control=controls,aggregate=totals))
    as_json(dest/"receipt.json",dict(code=sha(__file__),input=sha(z/"receipt.json"),
        measurements=sha(source),fit=sha(directory/"sealed.json"),clusters=5000,columns=len(NAMES),
        contrasts=len(totals),families=len(groups),max_error=max(r["max_sum_error"] for r in totals),
        hashes={p.name:sha(p) for p in dest.glob("*.csv")}))
    print("SEALED",len(profiles),len(groups),len(controls),len(totals))


if __name__=="__main__":
    run(masked.cli().parse_args())
