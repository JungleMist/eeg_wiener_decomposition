"""Local, aggregate-only support checks for alternative explanations of old results.

Use only saved predictions and old per-subject shares. A control gets equal
weight regardless of the number of other people meeting its calipers. The
comparisons are descriptive and never treated as independent observations.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.icunet_pair.protocol import as_json,require,sha,group_check
from scripts.icunet_pair.study import write_tables
from . import workbook
from .conditional import check,table,wins
from .historical import source
from .inventory import parser


def calipers(frame,left,right,clock,same_length=False):
    """Indices into a subject table. Apply the same criteria to both groups."""
    good=frame.supported.to_numpy() & frame.visits.eq(1).to_numpy()
    i=np.flatnonzero(left & good)
    j=np.flatnonzero(right & good)
    require(not len(np.intersect1d(i,j)),"Overlapping comparison")
    a=frame.age.to_numpy(float)
    g=frame.gender.to_numpy()
    t=frame.tick.to_numpy()
    s=frame.seconds.to_numpy()
    valid=(g[i,None]==g[None,j]) & (abs(a[i,None]-a[None,j])<=5)
    if same_length or clock:
        valid &= s[i,None]==s[None,j]
    if clock:
        valid &= abs(t[i,None]-t[None,j])<=2
    return i,j,valid


def summarize(frame,p,left,right,clock,rank=True,same_length=False):
    i,j,valid=calipers(frame,left,right,clock,same_length)
    attr=dict(eligible_left=len(i),eligible_right=len(j),left=int(valid.any(1).sum()),
              right=int(valid.any(0).sum()),pairs=int(valid.sum()))
    a=p[i];b=p[j]
    grid=wins(a,b) if rank and len(a) and len(b) else a[:,None]-b[None,:]
    x=valid.any(1)
    if not x.any():
        return dict(**attr,macro=np.nan,micro=np.nan,omit_min=np.nan,omit_max=np.nan)
    avg=((grid*valid).sum(1)[x]/valid.sum(1)[x])
    omit=(avg.sum()-avg)/(len(avg)-1) if len(avg)>1 else np.full(1,np.nan)
    return dict(**attr,macro=avg.mean(),micro=grid[valid].mean(),omit_min=omit.min(),omit_max=omit.max())


def comparisons(a,p,signals):
    require(np.isfinite(p).all() and a.index.is_unique and len(a)==len(p),"Invalid saved measurements")
    early=a.early.eq(1).to_numpy()
    c=a.y.eq(0).to_numpy()
    cases=a.y.eq(1).to_numpy()
    formal=cases & a.status.eq("MDD").to_numpy()
    require(early[cases].all() and (a.status[c]=="HEALTHY").all(),"Invalid labels")
    result=[]
    for other,j,clock in (("late_controls",c&~early,False),("late_duration",c&~early,False),
                          ("all_mdd",cases,True),
                          ("formal",formal,True),("unknown",cases&~formal,True)):
        x=c&early
        # Higher scores expected in early controls than late; in MDD than early controls.
        v=-p if not signals and clock else p
        same_length=clock or other=="late_duration"
        row=summarize(a,v,x,j,clock,not signals,same_length)
        result.append(dict(reference=other,clock=clock,same_length=same_length,**row))
    return result


def run(args):
    require(not args.server and group_check()["resolved"]==4,"Local historical inputs required")
    d=args.out
    r=source(args)
    ref=check(d/"history")
    meta=json.loads((d/"evidence/workbook.json").read_text())
    require(ref["source"]==sha(d/"replay.json") and meta["input"]==sha(args.workbook)
            and meta["code"]==sha(workbook.__file__),"Provenance changed")
    w=workbook.cohort(args.workbook)
    def load(relative):
        path=d.parent/relative
        require(sha(path)==ref["inputs"][relative],"Historical input changed")
        return pd.read_csv(path)
    data=load("mdd_coherent_share_delta/participant_band_share.csv")
    ranks=[];gaps=[];formal=[]
    for s in ("ec","eo"):
        t=r[r.state==s]
        u=table(t)
        link=t.merge(w,left_on=["pid","session"],right_on=["TDBRAIN_ID","session"],
                     validate="many_to_one").sort_values(["pid","session"]).drop_duplicates("pid")
        link=link.set_index("pid")
        require(np.array_equal(link.index,u.index) and set(link.gender)=={"0","1"} and
                link.formal_status.isin(["MDD","HEALTHY","UNKNOWN"]).all() and
                link.formal_status.eq("MDD").sum()==164 and
                link.indication.eq("MDD").eq(u.y.astype(bool)).all(),"Unmatched people")
        u["age"]=pd.to_numeric(link.age)
        require(np.isfinite(u.age).all(),"Unknown age")
        u["gender"]=link.gender
        u["status"]=link.formal_status
        sel=data[(data.dataset==s)&(data.phase=="g0.1")]
        for k,h in sel.groupby("band"):
            v=h.sort_values("participant_id")
            require(np.array_equal(v.participant_id,u.index) and np.array_equal(v.label,u.y),"Bad shares")
            z=comparisons(u,v.share.to_numpy(),True)
            gaps.extend(dict(state=s,band=k,**row) for row in z)
        for split,name in [("dev","validation_oof"),("test","holdout")]:
            a=u[u.fold.eq(0)==(split=="test")]
            for model,condition in [("xgboost","raw"),("xgboost","g0.1_combo"),("eegnet","g0.1_combo")]:
                key=f"mdd_{s}_cv/summary/{model}_{condition}_{name}.csv"
                v=load(key).sort_values("participant_id")
                require(np.array_equal(v.participant_id,a.index) and np.array_equal(v.true_label,a.y),
                        "Unexpected clinical subjects")
                p=v.pred_proba.to_numpy()
                ident=dict(state=s,split=split,model=model,condition=condition)
                ranks.extend(dict(**ident,**row) for row in comparisons(a,p,False))
                c=a.y.eq(0).to_numpy()
                for k in ["MDD","UNKNOWN"]:
                    y=a.status.eq(k).to_numpy()
                    early=c&a.early.eq(1).to_numpy()
                    formal.append(dict(**ident,label=k,n=int(y.sum()),early=int(early.sum()),
                                  auc=wins(p[y],p[c]).mean(),shared=wins(p[y],p[early]).mean(),
                                  other=wins(p[y],p[c&~early]).mean()))
    out=d/"comparability"
    write_tables(out,dict(matched_scores=ranks,matched_shares=gaps,status=formal))
    as_json(out/"receipt.json",dict(input=sha(d/"history/receipt.json"),workbook=meta["input"],
            code=sha(__file__),hashes={f.name:sha(f) for f in out.glob("*.csv")}))
    print("VERIFIED",len(ranks),len(gaps),len(formal))


if __name__=="__main__":
    p=parser()
    p.add_argument("--workbook",type=Path,default=Path.home()/"Downloads/TDBRAIN_participants_V3.1.xlsx")
    run(p.parse_args())
