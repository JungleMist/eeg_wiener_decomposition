"""Read-only outcome audit, with a negative control defined only among controls.

Verify AUROCs via direct positive/negative pair comparison. Match people on
duration and measured right derivative time without reusing visit-level rows.
No model fitting. Publish only aggregate tables.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scripts.icunet_pair.protocol import require,as_json,sha
from scripts.icunet_pair.study import write_tables
from .inventory import parser, checked_files

B=5000
ARCHIVE={
    "paired": ("paired_summary","paired/measured.npz",504),
    "legacy": ("arch_summary","legacy/models/measured.npz",416),
    "lattice": ("independent","lattice/models/scores.npz",148),
}
FAMILIES=("raw","g0.1_combo","g0.02_coherent","g01","ic","g01_s","g01_c","ic_u","ic_r")


def wins(x,y):
    """Half credit for a tied score."""
    u=np.asarray(x)[:,None]
    v=np.asarray(y)[None,:]
    require(u.shape[0]>0 and v.shape[1]>0 and np.isfinite(u).all() and np.isfinite(v).all(),
            "Empty selected stratum")
    return (u>v).astype(float)+.5*(u==v)


def boot_ci(matrix):
    rng=np.random.default_rng(20261227)
    a,b=matrix.shape
    wa=rng.multinomial(a,np.full(a,1/a),size=B)
    wb=rng.multinomial(b,np.full(b,1/b),size=B)
    sample=((wa@matrix)*wb).sum(1)/(a*b)
    return np.quantile(sample,[.025,.975])


def table(df):
    x=df.copy()
    x["early"]=(x.jump_s<120.1).astype(int)
    g=x.groupby("pid",sort=True)
    require((g.diagnosis.nunique()==1).all() and (g.early.nunique()==1).all()
            and (g.fold.nunique()==1).all(),"Split, timing or diagnosis changed across visits")
    a=g.agg(y=("diagnosis","first"),fold=("fold","first"),early=("early","first"),
          supported=("strong","min"),visits=("id","count"),seconds=("seconds","first"),
          tick=("jump_sample_right","first"),lag=("lag_500","first"))
    require(a.early[a.y==1].eq(1).all(),"Unexpected late positive")
    return a


def match(u,p,how):
    """Use the same number of votes per matched control. Sensitivity excludes repeat visits."""
    ok=(u.visits==1)&u.supported
    i=np.where(ok&u.y.eq(1))[0]
    j=np.where(ok&u.y.eq(0)&u.early.eq(1))[0]
    z=u.seconds.to_numpy()
    measure=u.lag.to_numpy() if how=="lag_exact" else u.tick.to_numpy()
    close=np.abs(measure[i,None]-measure[None,j])<=(2 if how=="8ms" else 0)
    mask=close&(z[i,None]==z[None,j])
    used=mask.any(0)
    require(used.sum()>=2,"Too few matched controls")
    value=wins(p[i],p[j])
    ranks=(value*mask).sum(0)[used]/mask.sum(0)[used]
    leave_out=(ranks.sum()-ranks)/(len(ranks)-1)
    return dict(match=how,control=int(used.sum()),mdd=int(mask.any(1).sum()),pairs=int(mask.sum()),
           macro=float(ranks.mean()),micro=float(value[mask].mean()),
           omit_one_control_min=leave_out.min(),omit_one_control_max=leave_out.max())


def diagnosis(u,p,meta):
    require(p.shape==(len(u),) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Invalid subject output")
    c=u.y.eq(0).to_numpy()
    e=u.early.eq(1).to_numpy()
    early,late=c&e,c&~e
    a=wins(p[~c],p[early]);b=wins(p[~c],p[late])
    control=wins(p[early],p[late])
    ci=boot_ci(control)
    one=(u.visits==1).to_numpy()&u.supported.to_numpy()
    refined=wins(p[early&one],p[late&one])
    auc=wins(p[~c],p[c]).mean()
    require(abs(auc-(a.sum()+b.sum())/(a.size+b.size))<1e-12,"Nonadditive AUC")
    out=dict(**meta,n=len(u),actual=auc,shared=a.mean(),other=b.mean(),
        mdd=int((~c).sum()),early=int(early.sum()),late=int(late.sum()),
        ctrl_auc=control.mean(),ctrl_auc_lo=ci[0],ctrl_auc_hi=ci[1],
        ctrl_single=refined.mean(),n_single_early=refined.shape[0],n_single_late=refined.shape[1],
        ctrl_early_mean=p[early].mean(),ctrl_late_mean=p[late].mean(),
        fp05_early=int((p[early]>=.5).sum()),fp05_late=int((p[late]>=.5).sum()))
    pairs=[dict(**meta,**match(u,p,k)) for k in ("8ms","sample_exact","lag_exact")]
    return out,pairs


def population(args):
    m,_=checked_files(args)
    root=args.out/"private"
    orig=json.loads((args.out/"localization.json").read_text())
    f=root/"recordings.csv"
    require(sha(f)==orig["recordings.csv"],"Changed source times")
    t=pd.read_csv(f)
    require(t.id.is_unique and np.array_equal(t.id,m.id) and np.array_equal(t.sha,m.sha),"Source identity changed")
    return t


def check(root):
    q=json.loads((root/"receipt.json").read_text())
    require(q["hashes"] and all(sha(root/k)==v for k,v in q["hashes"].items()),"Changed summaries")
    return q


def saved(args,source):
    base=args.out.parent
    previous=args.out/"history"
    q=check(previous)
    s=pd.read_csv(previous/"scores.csv")
    metrics=[];pairs=[]
    files={}
    for row in s.itertuples():
        name="validation_oof" if row.split=="dev" else "holdout"
        folder=base/("mdd_"+row.state+"_cv")/"summary"
        chosen=source[(source.state==row.state)&(source.fold.eq(0)==(row.split=="test"))]
        pop=table(chosen)
        path=folder/(row.method+"_"+row.condition+"_"+name+".csv")
        pred=pd.read_csv(path).sort_values("participant_id")
        key=str(path.relative_to(base))
        files[key]=sha(path)
        require(files[key]==q["inputs"][key] and np.array_equal(pred.participant_id,pop.index)
           and np.array_equal(pred.true_label,pop.y),"Old model mismatch")
        p=pred.pred_proba.to_numpy()
        meta=dict(split=row.split,mode=row.method,arm="saved",condition=row.condition,task=row.state)
        item,detail=diagnosis(pop,p,meta)
        if row.split=="test":
            index=folder/"holdout_comparison.csv"
            files[str(index.relative_to(base))]=sha(index)
            a=pd.read_csv(index).set_index(["method","condition"]).loc[(row.method,row.condition)]
            label=(p>=a.threshold).astype(int)
            require(np.array_equal(label,pred.predicted_label),"Old threshold mismatch")
            item.update(threshold=a.threshold,fp_early=label[(pop.y==0)&(pop.early==1)].sum(),
                        fp_late=label[(pop.y==0)&(pop.early==0)].sum(),tp=label[pop.y==1].sum())
        metrics.append(dict(**item,delta=item["actual"]-row.auc));pairs.extend(detail)
    return metrics,pairs,files


def replay(args,source):
    name,fn,count=ARCHIVE[args.study]
    folder=args.out/name
    q=check(folder)
    file=args.out/fn
    require(args.server and q["individual"]==sha(file),"Changed individual outputs")
    s=pd.read_csv(folder/"metrics.csv")
    require(len(s)==count,"Unanticipated result count")
    if args.study=="paired":
        source=source[source.paired]
    metrics=[];pairs=[];states=[]
    with np.load(file,allow_pickle=False) as a:
        if args.study=="legacy":
            require(np.array_equal(a["ids"],source.sort_values(["state","pid","session"]).id),
                    "Legacy manifest order changed")
        pops={(k,t):table(source[(source.state==t)&(source.fold.eq(0)==(k=="test"))])
              for k in ("dev","test") for t in ("ec","eo")}
        for row in s.itertuples():
            mode=getattr(row,"mode","refit")
            task=row.task if args.study=="paired" else row.state
            arm=row.subset if args.study=="paired" else row.arm
            meta=dict(split=row.split,mode=mode,arm=arm,condition=row.condition,task=task)
            if args.study=="paired":
                key="_".join([row.split,mode,arm,task,row.condition])
                p=a[key+"_p"].astype(float)
            elif args.study=="legacy":
                p=a["_".join([task,row.split,mode,arm,row.condition])].astype(float)
            else:
                p=a["_".join([task,row.split,row.condition,arm])].astype(float)
            if task=="state":
                require(p.shape==(len(pops[row.split,"ec"]),2),"Wrong paired state targets")
                rho=spearmanr(a[key+"_D"],a[key+"_anchor"]).statistic
                require(np.isclose(rho,row.matched_rho,atol=1.e-9,equal_nan=True),"Spearman mismatch")
                val=wins(p[:,0],p[:,1]).mean()
                states.append(dict(**meta,actual=val,delta=val-row.auc,matched=rho,
                        within_person=float(np.mean((p[:,0]>p[:,1])+.5*(p[:,0]==p[:,1])))))
                continue
            pop=pops[row.split,task]
            require(len(pop)==row.n,"Wrong diagnosis set")
            item,detail=diagnosis(pop,p,meta)
            metrics.append(dict(**item,delta=item["actual"]-row.auc));pairs.extend(detail)
    return metrics,pairs,states,{"receipt":sha(folder/"receipt.json"),"individual":sha(file)}


def run(args):
    source=population(args)
    if args.study=="saved":
        metrics,pairs,inputs=saved(args,source)
        states=[]
    else:
        metrics,pairs,states,inputs=replay(args,source)
    dest=args.out/"stratified"/args.study
    dest.mkdir(exist_ok=True,parents=True)
    error=max(abs(r["delta"]) for r in [*metrics,*states])
    require(error<1.e-9,"Archived metric error")
    tables={"controls":metrics,"matched":pairs}
    if states: tables.update(state=states)
    write_tables(dest,tables)
    as_json(dest/"receipt.json",dict(study=args.study,checks=len(metrics)+len(states),
        pairs=len(pairs),max_abs_auc=error,clusters=B,inputs=inputs,code=sha(__file__),
        hashes={f.name:sha(f) for f in dest.glob("*.csv")}))
    print("VERIFIED",args.study,len(metrics),len(states),len(pairs),error)


if __name__=="__main__":
    p=parser()
    p.add_argument("--study",choices=["saved",*ARCHIVE],required=True)
    run(p.parse_args())
