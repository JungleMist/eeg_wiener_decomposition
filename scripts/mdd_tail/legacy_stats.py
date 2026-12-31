"""Matched sensitivity of the historical classifier and 22-channel coherent-power fraction."""
from __future__ import annotations
from collections import defaultdict
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import false_discovery_control
from scripts.icunet_pair.protocol import CH,NAMES,sha,as_json,require,order_check
from scripts.icunet_pair.statistics import est
from scripts.icunet_pair.study import write_tables
from . import cohort,importance,legacy_fit
from .inventory import parser
from .legacy_features import BANDS
from .legacy_wave import CONDITIONS,BANKS,PHASES,ARMS
from .legacy_fit import verify,selectors,keys,location,recover
from .cohort import Cohort,diff

COMPARISONS=[("remove","full"),("prefix","full"),("suffix","full"),("prefix","suffix")]


def gather(df,root,state,k):
    """All visits of development subjects are held out once. Test is a ten-model average."""
    banks=tuple(BANKS[i] for i in CONDITIONS[k])
    result=defaultdict(dict)
    for f in range(1,11):
        train,te=selectors(df,state,f)
        for arm in ARMS:
            file=location(root,(state,f,arm,k))/"values.npz"
            with np.load(file,allow_pickle=False) as z:
                order_check(z["names"],NAMES);order_check(z["banks"],banks)
                require(np.array_equal(z["te"],te) and np.array_equal(z["tr"],train)
                        and np.array_equal(z["labels"],df.diagnosis[te]),"Wrong held-out set")
                for target in ARMS if arm=="full" else (arm,):
                    p=z[target+"_p"]
                    phi=z[target+"_phi"]
                    m=z[target+"_margin"]
                    require(abs(phi.sum(1)+float(z[target+"_base"])-m).max()<1e-4 and
                        np.allclose(expit(m),p,atol=1.e-6) and phi.shape==(len(te),333*len(banks)),
                        "SHAP or prediction drift")
                    key=("refit" if arm==target else "frozen",target)
                    d=result[key]
                    for name,arr in (("p",p),("mass",abs(phi)),("count",np.ones(len(te),dtype=int))):
                        if name not in d:
                            d[name]=np.zeros((len(df),)+arr.shape[1:])
                        d[name][te]+=arr
    result["frozen","full"]=result["refit","full"]
    return result


def outcomes(df,root):
    scores=[]; shap=[]; support=[]; compare=[]; people={};full_gap=[]
    for state in ("ec","eo"):
        pops=[Cohort(df,state,split) for split in ("dev","test")]
        reference={}
        for k,index in CONDITIONS.items():
            banks=tuple(BANKS[i] for i in index)
            g=gather(df,root,state,k)
            for pop in pops:
                ix=pop.index
                expected=1 if pop.split=="dev" else 10
                for mode in ("refit","frozen"):
                    performance={}
                    base=dict(**pop.meta,condition=k,mode=mode)
                    for tag in ARMS:
                        d=g[mode,tag]
                        require((d["count"][ix]==expected).all(),"Incomplete ensemble")
                        p=pop.avg(d["p"][ix]/expected)
                        u=pop.avg(d["mass"][ix]/expected)
                        metrics,loss,boot=pop.empirical(p)
                        summary,_=importance.masses(u,banks)
                        meta=dict(**base,arm=tag)
                        scores.append(dict(**meta,**metrics))
                        support.append(dict(**meta,**pop.overlap(p)))
                        shap.append(dict(**meta,**summary))
                        performance[tag]=(metrics,loss,boot,p)
                        code=f"{state}_{pop.split}_{mode}_{tag}_{k}"
                        people[code]=p
                        if k=="raw":
                            reference[pop.split,mode,tag]=performance[tag]
                        else:
                            ref=reference[pop.split,mode,tag]
                            compare.append(dict(**base,second="raw",left=tag,right=tag,
                                                **diff(performance[tag],ref)))
                    for left,right in COMPARISONS:
                        v,w=performance[left],performance[right]
                        compare.append(dict(**base,second=k,left=left,right=right,**diff(v,w)))
                        if k!="raw":
                            a=reference[pop.split,mode,left];b=reference[pop.split,mode,right]
                            x=(v[0]["auc"]-a[0]["auc"])-(w[0]["auc"]-b[0]["auc"])
                            bs=(v[2]-a[2])-(w[2]-b[2])
                            full_gap.append(dict(**base,left=left,right=right,**est("change",x,bs)))
            print("CHECKED",state,k,flush=True)
    return dict(metrics=scores,importance=shap,support=support,contrasts=compare,
                benefit_change=full_gap),people


def shares(df,a):
    rows=[];contrasts=[];detail=[];people={}
    for s in ("ec","eo"):
        pop=Cohort(df,s,"all")
        for j,g in enumerate(PHASES):
            for b,band in enumerate(BANDS):
                cache={}
                prefix={**pop.meta,"phase":g,"band":band}
                for tag in ARMS:
                    h=pop.avg(a[tag+"_share"][pop.index,j,:,b])
                    value=h.mean(1)
                    row,bs=pop.share(value)
                    same=value[(pop.y==0)&pop.early].mean()-value[pop.y==1].mean()
                    by_channel=h[pop.y==0].mean(0)-h[pop.y==1].mean(0)
                    detail.append(dict(**prefix,arm=tag,**dict(zip(CH,by_channel))))
                    rows.append(dict(**prefix,arm=tag,**row,same_clock_gap=same))
                    cache[tag]=(value,row["gap"],bs)
                    people[f"{s}_{g}_{band}_{tag}"]=value
                for left,right in COMPARISONS:
                    v,d,bs=cache[left];u,c,bt=cache[right]
                    contrasts.append(dict(**prefix,left=left,right=right,
                         **est("change",d-c,bs-bt),absolute_change=np.mean(abs(v-u)),
                         control_change=(v-u)[pop.y==0].mean(),mdd_change=(v-u)[pop.y==1].mean()))
    tab=pd.DataFrame(rows)
    tab["bh_per_arm"]=tab.groupby("arm").p.transform(lambda x:false_discovery_control(x.to_numpy()))
    tab["bh_all"]=false_discovery_control(tab.p.to_numpy())
    return dict(shares=tab,share_contrasts=contrasts,share_channels=detail),people


def run(args):
    df,a,signature,sig,audit=verify(args)
    root=args.out/"legacy/models"
    out=args.out/"arch_summary"
    receipt=json.loads((root/"sealed.json").read_text())
    require(receipt["sig"]==sig and receipt["contract"]==signature and receipt["audit"]==sha(root/"prechecks.csv")
            and receipt["checks"]==[recover(root,k,sig) for k in keys()],"Legacy model verification failed")
    pd.testing.assert_frame_equal(audit,pd.read_csv(root/"prechecks.csv"),check_dtype=False,check_exact=True)
    loc=pd.read_csv(args.out/"private/recordings.csv").set_index("id").loc[df.id]
    for col in ("jump_s","cut_max_uv"):
        df[col]=loc[col].to_numpy()
    analyses,p=outcomes(df,root)
    share_tables,v=shares(df,a)
    np.savez_compressed(root/"measured.npz",**p,**v,ids=df.id.to_numpy(str))
    verify_table=a["verification"]
    checks=[dict(state=k["job"][0],fold=k["job"][1],arm=k["job"][2],condition=k["job"][3],
            error=k["max_error"],threads=k["threads"],device=k["device"],rounds=k["rounds"],
            values=k["hashes"]["values.npz"],booster=k["hashes"]["model.ubj"]) for k in receipt["checks"]]
    retry=pd.read_csv(root.parent/"retries.csv")
    summary=retry.groupby(["arm","phase","epoch","channel"],as_index=False).agg(
        n=("id","nunique"),bins=("id","size"),max_before=("before","max"),max_after=("after","max"))
    write_tables(out,{**analyses,**share_tables,"checks":checks,"gates":audit,"bins":summary,
                  "coverage":pd.read_csv(root.parent/"coverage.csv")})
    as_json(out/"receipt.json",dict(contract=signature,inputs=sig,fits=len(checks),clusters=5000,
        modules={m:sha(p) for m,p in [("stats",__file__),("fit",legacy_fit.__file__),
                ("cohort",cohort.__file__),("importance",importance.__file__)]},
        group_checks=int(audit.planned.sum()),candidates=int(audit.evaluated.sum()),
        bounded=int(audit.bounded.sum()),bins=len(retry),reference_error=verify_table.max((0,1)).tolist(),
        flat_reasons=a["flat_reasons"].sum(0).tolist(),max_error=max(c["error"] for c in checks),
        individual=sha(root/"measured.npz"),hashes={f.name:sha(f) for f in out.glob("*.csv")}))
    print("COMPLETE",len(analyses["metrics"]),len(share_tables["shares"]))


if __name__=="__main__":
    run(parser().parse_args())
