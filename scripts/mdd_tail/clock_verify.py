"""Independent verification and paired inference for simulated boundary timing.

The label-assigned and swapped assignments deliberately use the outcome.
They are stress tests of a fixed function and never generalization metrics.
"""
from __future__ import annotations
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from scripts.icunet_pair.design import parts,TASKS,DETAILED
from scripts.icunet_pair.protocol import CH,NAMES,require,sha,as_json,order_check
from scripts.icunet_pair.study import write_tables
from scripts.icunet_pair.statistics import Bootstrap,est
from .inventory import parser
from .clock_shift import checked,CLOCK
from .engine import validate
from .paired import coverage
from . import paired_fit


def signals(args,hold,q,v):
    src=args.out/"private/clock"
    keys=json.loads((src/"waves.json").read_text())
    require(set(hold.id)==set(keys),"Different holdout")
    gates=pd.read_csv(src/"gates.csv").set_index(["id","arm"])
    rows=[]
    for i,r in enumerate(hold.itertuples()):
        p=src/q["sig"]/(r.id+".npz")
        require(sha(p)==keys[r.id],"Changed clock wave")
        with np.load(p,allow_pickle=False) as z:
            require(str(z["id"])==r.id and str(z["source"])==r.sha and str(z["contract"])==q["sig"],
                    "Unexpected source")
            for tag in CLOCK:
                a={f[len(tag)+1:]:z[f] for f in z.files if f.startswith(tag+"_")}
                flat,err=validate(a)
                require(np.array_equal(flat,v[tag+"_flat"][i]) and
                        abs(err-gates.loc[(r.id,tag),"error"])<1e-10,"Gate audit changed")
                for b,c,j in np.argwhere(flat):
                    ix=(a["starts"]<(j+1)*500)&(a["starts"]+2500>j*500)
                    d=a["diag"][ix,c]
                    rows.append(dict(id=r.id,state=r.state,arm=tag,bank=a["banks"][b],channel=CH[c],
                              window=j,start=j*4,contributors=int(ix.sum()),below=int((d[:,1]==1).sum()),
                              phase_zero=int(((d[:,1]==0)&(d[:,4]==0)).sum())))
    pd.DataFrame(rows).to_csv(src/"clock_zeros.csv",index=False)
    t=[row for k in CLOCK for row in coverage(hold,k,v[k+"_flat"])]
    pd.testing.assert_frame_equal(pd.DataFrame(t),pd.read_csv(src/"coverage.csv"),check_dtype=False,check_exact=True)
    return rows


def run(args):
    df,_,hold,v,q=checked(args)
    root=args.out/"injections"
    src=args.out/"private/clock"
    seal=json.loads((root/"receipt.json").read_text())
    require(seal["individual"]==sha(src/"scores.npz") and seal["artifacts"]==q["files"]
       and all(sha(root/k)==h for k,h in seal["hashes"].items()),"Different clock trial")
    logs=signals(args,hold,q,v)
    ydf=hold[hold.state.eq("ec")]
    uni=ydf.groupby("pid").diagnosis.first().sort_index()
    y=uni.to_numpy()
    n=len(y)
    require(n==98 and y.sum()==63 and np.array_equal(hold.state.values,np.tile(["ec","eo"],len(ydf))),
            "Unmatched subjects")
    boot=Bootstrap(y)
    label=hold.pid.to_numpy()
    def mean(x,keys):
        return pd.Series(x,index=keys,dtype="float64").groupby(level=0).mean().loc[uni.index].to_numpy()
    def reduce(x,task):
        if task=="state":
            return np.stack([mean(x[i::2],label[i::2]) for i in (0,1)],axis=1)
        return mean(x,label[::2])
    # Independently recompute patient means and matched feature contributions.
    metrics=pd.read_csv(root/"metrics.csv").set_index(["task","condition","subset"])
    moves=pd.read_csv(root/"changes.csv").query("group=='all'").set_index(["task","condition"])
    verify=[];branch=[];tested=[];related=[];changed={}
    with np.load(src/"scores.npz",allow_pickle=False) as a:
        require(len(a.files)==189,"Missing predictions")
        for t in TASKS:
            yy=np.tile([1,0],n) if t=="state" else y
            for c in DETAILED:
                prob={};phi={};margins={}
                for tag in ("baseline",*CLOCK):
                    prefix=f"{t}_{c}_{tag}_"
                    p=a[prefix+"p"];z=a[prefix+"phi"];m=a[prefix+"margin"]
                    require(z.shape==(len(m),333*len(parts(c))) and np.isfinite(z).all()
                          and np.allclose(expit(m),p,rtol=1e-6,atol=1.e-7),"Invalid frozen outputs")
                    prob[tag]=reduce(p,t);phi[tag]=z;margins[tag]=m
                    roc=roc_auc_score(yy,prob[tag].ravel())
                    delta=abs(roc-metrics.loc[(t,c,tag),"auc"])
                    require(delta<1e-10,"Inconsistent score")
                    verify.append(dict(task=t,condition=c,arm=tag,auc=roc,delta=delta))
                if t=="state":continue
                e=prob["early"];l=prob["late"]
                dp=e-l
                r=moves.loc[(t,c)]
                require(abs(dp.mean()-r.probability)<1.e-10 and int((dp>0).sum())==r.n_up and
                        int(((e>=.5)&(l<.5)).sum())==r.to_mdd,"Different intervention size")
                changed[t,c]=dp
                f=phi["early"]-phi["late"]
                d=reduce(margins["early"]-margins["late"],t)
                s=reduce(f[:,:333].sum(1),t)
                h=reduce(f[:,333:].sum(1),t)
                require(np.max(abs(s+h-d))<1e-4,"SHAP shifts not additive")
                if c in ("ic","g01"):
                    share=(boot.w@h)/(boot.w@d)
                    branch.append(dict(task=t,condition=c,**boot.mean("margin",d),
                        **boot.mean("first",s),**boot.mean("second",h),
                        **est("fraction",h.mean()/d.mean(),share)))
                for name,p in (("observed",prob["baseline"]),("all_early",e),("all_late",l),
                                ("label_aligned",np.where(y==1,e,l)),("label_reversed",np.where(y==1,l,e))):
                    value,b=boot.auc(p)
                    tested.append(dict(task=t,condition=c,assignment=name,n=n,
                                       **est("auc",value,b),p_mdd=p[y==1].mean(),p_control=p[y==0].mean()))
            if t!="state":
                for first,second in [("g01","ic"),("g01_c","g01_s"),("ic_r","ic_u"),("g01","raw")]:
                    related.append(dict(task=t,first=first,second=second,
                        **boot.mean("sensitivity_delta",changed[t,first]-changed[t,second])))
    output=args.out/"verified"
    zeros=pd.DataFrame(logs).groupby(["arm","state","bank","channel","start"],as_index=False).agg(
        n=("id","size"),contributors=("contributors","sum"),below=("below","sum"),phase_zero=("phase_zero","sum"))
    write_tables(output,dict(verification=verify,margin=branch,stress=tested,relative=related,phase_suppression=zeros))
    as_json(output/"receipt.json",dict(code=sha(__file__),input=sha(root/"receipt.json"),trials=len(verify),
        zeros=sha(src/"clock_zeros.csv"),clusters=5000,hashes={f.name:sha(f) for f in output.glob("*.csv")}))
    print("VERIFIED",len(verify),len(logs),max(t["delta"] for t in verify))


if __name__=="__main__":
    run(parser().parse_args())
