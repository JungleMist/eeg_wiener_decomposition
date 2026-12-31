"""Read-only paired-state simultaneous intervals on previously scored subjects.

Resample people once, using the same draw in EC and EO, all feature sets and
both 108 s positions. The restricted cohort is an evaluation sensitivity only.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from scripts.icunet_pair.protocol import CH, group_check, order_check, as_json, require, sha
from scripts.icunet_pair.study import write_tables
from scripts.icunet_pair.statistics import Bootstrap
from . import conditional, legacy_fit, legacy_stats
from .inventory import parser
from .legacy_wave import PHASES, ARMS, CONDITIONS
from .legacy_features import BANDS


def interval_family(rows):
    """Single-step max absolute standardized deviations, no independence assumption."""
    meta,center,draws=zip(*rows)
    effect=np.asarray(center)
    samples=np.stack(draws,axis=1)
    require(samples.ndim==2 and samples.shape[1]==len(effect) and np.isfinite(samples).all()
            and np.isfinite(effect).all(),"Incomplete paired draws")
    sd=samples.std(axis=0,ddof=1)
    use=sd>1.e-14
    require(use.any(),"No estimable comparison")
    delta=(samples[:,use]-effect[use])/sd[use]
    c=np.quantile(abs(delta).max(1),.95)
    low,high=np.quantile(samples,[.025,.975],axis=0)
    result=[]
    for i,k in enumerate(meta):
        width=sd[i]*c if use[i] else np.nan
        result.append(dict(**k,estimate=effect[i],lo=low[i],hi=high[i],sd=sd[i],
                           active=int(use.sum()),size=len(rows),critical=c,
                           joint_lo=effect[i]-width,joint_hi=effect[i]+width))
    return result


def difference(u,v):
    a,b=u; c,d=v
    return a-c,b-d


def subsets(rows,repaired):
    """Mask complete people only. Never drop just one visit or one eye state."""
    shared=rows.groupby("pid").state.nunique().eq(2)
    ids=shared.index[shared]
    d=rows[rows.pid.isin(ids)].copy()
    require(len(ids)==489 and d.paired.all() and d.groupby("pid").fold.nunique().eq(1).all()
            and (d.groupby("pid").diagnosis.nunique()==1).all()
            and d.groupby(["pid","session"]).state.nunique().eq(2).all()
            and not d.duplicated(["pid","session","state"]).any(),"Unpaired records")
    flags=pd.DataFrame({"weak":~d.strong,"early_outlier":d.early_max_uv>1000,
              "duplicate":d.sha.duplicated(keep=False),"numerical":d.id.isin(repaired)})
    flags=flags.groupby(d.pid).max()
    flags["exclude"]=flags.any(axis=1)
    meta=d.drop_duplicates("pid").set_index("pid").loc[flags.index,["fold","diagnosis"]]
    flags=flags.join(meta)
    tally=[]
    for split,part in (("all",flags),("test",flags[flags.fold==0]),("dev",flags[flags.fold>0])):
        for y,t in part.groupby("diagnosis"):
            tally.append(dict(split=split,label=int(y),n=len(t),**{
              k:int(t[k].sum()) for k in ("weak","early_outlier","duplicate","numerical","exclude")}))
    return flags, tally


def get_verified(args):
    root=args.out
    ref=root/"arch_summary"
    note=conditional.check(ref)
    cond=conditional.check(root/"stratified/legacy")
    subjects=root/"legacy/models/measured.npz"
    require(sha(subjects)==note["individual"]==cond["inputs"]["individual"] and
            sha(ref/"receipt.json")==cond["inputs"]["receipt"] and cond["checks"]==416
            and cond["max_abs_auc"]<1.e-9 and note["fits"]==1040 and note["max_error"]<1.e-4,
            "Results or verification changed")
    a,x,contract,sig,check=legacy_fit.verify(args)
    require(contract==note["contract"] and sig==note["inputs"]
        and note["modules"]["stats"]==sha(legacy_stats.__file__)
        and note["modules"]["fit"]==sha(legacy_fit.__file__)
        and group_check()["resolved"]==4 and group_check()["targets"]==22,"Source or model drift")
    order_check(x["channels"],CH)
    pd.testing.assert_frame_equal(check,pd.read_csv(ref/"gates.csv"),check_dtype=False,check_exact=True)
    rows=conditional.population(args).sort_values(["state","pid","session"]).reset_index(drop=True)
    require(np.array_equal(a.id,rows.id) and np.array_equal(a.sha,rows.sha),
            "Wrong ordering of subjects")
    repeated=pd.read_csv(root/"legacy/retries.csv")
    require(len(repeated)==note["bins"],"Retry count changed")
    with np.load(subjects,allow_pickle=False) as src:
        require(np.array_equal(rows.id,src["ids"]),"Different prediction record order")
        values={k:src[k] for k in src.files if k!="ids"}
    require(len(values)==416+160,"Incomplete archive")
    return rows,repeated.id.unique(),values,note


def analysis(rows,v,flags,scope):
    """Joint bootstrap of held-out AUROC and of all-participant band shares."""
    data=flags if scope=="paired" else flags[~flags.exclude]
    te=data.query("fold==0")
    families=defaultdict(list)
    b1=Bootstrap(te.diagnosis.to_numpy(),seed=20261227)
    b2=Bootstrap(data.diagnosis.to_numpy(),seed=20261227)
    require(te.diagnosis.nunique()==2 and (te.diagnosis.value_counts()>1).all(),
            "Insufficient two-class support")
    for state in ("ec","eo"):
        r=rows[rows.state==state]
        tests=conditional.table(r.query("fold==0"))
        whole=conditional.table(r)
        held=tests.index.get_indexer(te.index)
        full=whole.index.get_indexer(data.index)
        require((held>=0).all() and (full>=0).all()
                and np.array_equal(tests.y.to_numpy()[held],b1.y)
                and np.array_equal(whole.y.to_numpy()[full],b2.y),"Mismatched joint labels")
        ctrl=~b1.m
        timing=tests.early.to_numpy()[held].astype(bool)
        require(timing[b1.m].all() and (ctrl&timing).sum()>=2 and (ctrl&~timing).sum()>2,
                "No comparable controls")
        common=dict(scope=scope,state=state,n=b1.n,mdd=b1.m.sum(),early_controls=(ctrl&timing).sum())
        for condition in CONDITIONS:
            auc={};p={}
            for arm in ARMS:
                prob=v[f"{state}_test_refit_{arm}_{condition}"]
                require(prob.shape==(len(tests),) and np.all((prob>=0)&(prob<=1)), "Unknown test scores")
                p[arm]=prob[held]
                auc[arm]=b1.auc(p[arm])
            if condition=="raw":
                base=auc
            meta=dict(**common,condition=condition,**{k:s[0] for k,s in auc.items()},
                  prefix_early=conditional.wins(p["prefix"][b1.m],p["prefix"][ctrl&timing]).mean(),
                  prefix_control=conditional.wins(p["prefix"][ctrl&timing],p["prefix"][ctrl&~timing]).mean())
            seq=[("prefix_minus_suffix",difference(auc["prefix"],auc["suffix"])),
                 ("remove_minus_full",difference(auc["remove"],auc["full"]))]
            if condition!="raw":
                gain=difference(auc["prefix"],base["prefix"])
                seq.extend([("prefix_minus_raw",gain),
                       ("gain_shift",difference(gain,difference(auc["suffix"],base["suffix"])))])
            for tag,(effect,draws) in seq:
                families[tag].append((dict(**meta,comparison=tag),effect,draws))
        for phase in PHASES:
            for band in BANDS:
                gap={}
                for arm in ARMS:
                    values=v[f"{state}_{phase}_{band}_{arm}"]
                    require(values.shape==(len(whole),) and np.all((values>=0)&(values<=1)),"Invalid share")
                    z=values[full]
                    delta=z[~b2.m].mean()-z[b2.m].mean()
                    signs=np.where(b2.m,-1/b2.m.mean(),1/(~b2.m).mean())
                    gap[arm]=(delta,b2.w@(signs*z))
                meta=dict(scope=scope,state=state,n=b2.n,mdd=b2.m.sum(),phase=phase,band=band,
                          **{k:kx[0] for k,kx in gap.items()})
                for tag,(effect,draws) in (("gap_prefix",gap["prefix"]),
                        ("gap_prefix_minus_suffix",difference(gap["prefix"],gap["suffix"])),
                        ("gap_remove_minus_full",difference(gap["remove"],gap["full"]))):
                    families[tag].append((dict(**meta,comparison=tag),effect,draws))
    classification=[];shares=[]
    for k,h in families.items():
        if k.startswith("gap_"):
            require(len(h)==40,"Changed share family")
            shares.extend(interval_family(h))
        else:
            require(len(h)==(24 if k in ("prefix_minus_raw","gain_shift") else 26),"Changed classifier family")
            classification.extend(interval_family(h))
    return classification,shares


def run(args):
    rows,repair,v,q=get_verified(args)
    flags,tally=subsets(rows,repair)
    classifier=[];shares=[]
    for scope in ("paired","restricted"):
        a,b=analysis(rows,v,flags,scope)
        classifier.extend(a);shares.extend(b)
        print("CHECKED",scope,len(a),len(b))
    t=pd.DataFrame(classifier)
    old=pd.read_csv(args.out/"arch_summary/metrics.csv").query(
        "state=='eo' and split=='test' and mode=='refit'").set_index(["condition","arm"])
    for row in t.query("scope=='paired' and state=='eo' and comparison=='prefix_minus_suffix'").itertuples():
        for k in ARMS:
            require(abs(getattr(row,k)-old.loc[(row.condition,k),"auc"])<1.e-9,
                    "EO full holdout equality check failed")
    dest=args.out/"additional"
    write_tables(dest,dict(contrasts=classifier,shares=shares,exclusions=tally))
    as_json(dest/"receipt.json",dict(input=sha(args.out/"arch_summary/receipt.json"),
        source=q["individual"],code=sha(__file__),bootstrap=5000,seed=20261227,n=len(flags),
        test=int((flags.fold==0).sum()),restricted=int((~flags.exclude).sum()),
        restricted_test=int(((flags.fold==0)&~flags.exclude).sum()),
        hashes={f.name:sha(f) for f in dest.glob("*.csv")}))
    print("SEALED",len(classifier),len(shares))


if __name__=="__main__":
    run(parser().parse_args())
