"""Is the change in the signed O1/O2 SHAP–Oz gap specific to the end of a record?"""
import numpy as np
import pandas as pd

from scripts.icunet_pair.alignment import samples
from scripts.icunet_pair.protocol import CH,group_check,sha,as_json,require
from scripts.icunet_pair.statistics import Bootstrap,safe_corr
from scripts.icunet_pair.study import write_tables
from scripts.icunet_pair.temporal_alignment import rank_estimate
from .conditional import check,table,population
from .inventory import parser


def gates(root):
    q=check(root)
    c=pd.read_csv(root/"coverage.csv")
    b=pd.read_csv(root/"gates.csv")
    require(tuple(c.columns[-22:])==CH and c.actual.eq(22).all() and not c.missing.any() and
            all(c.loc[:,list(CH)].sum(axis=1)==c.nonflat) and c.flat_records.sum()==0
            and c.groupby(["state","arm","fold"]).bank.nunique().eq(5).all()
            and c.expected.sum()==26934600 and c.nonflat.sum()==26934578 and
            (c.loc[c.expected!=c.nonflat,"bank"]=="g01_c").all(),"Coverage mismatch")
    require(group_check()["resolved"]==4 and (b.groups==b.expected).all() and
            not b.below.any() and b.processed.sum()==1515800 and b.groups.sum()==275600,
            "Incomplete group coverage")
    return q


def run(args):
    d=args.out/"paired_summary"
    orig=gates(d)
    root=args.out/"stratified"/"paired"
    checked=check(root)
    source=population(args)
    fn=args.out/"paired"/"measured.npz"
    require(args.server and sha(fn)==orig["individual"]==checked["inputs"]["individual"] and
            sha(d/"receipt.json")==checked["inputs"]["receipt"],"Score audit mismatch")
    m=pd.read_csv(d/"metrics.csv").query("task=='state'").set_index(["split","mode","subset","condition"])
    gaps=[]
    counts=[]
    results=[]
    with np.load(fn,allow_pickle=False) as store:
        for split,mode in (("dev","refit"),("test","refit"),("test","frozen")):
            sub=source[source.paired & source.state.eq("ec") & (source.fold.eq(0)==(split=="test"))]
            u=table(sub)
            weights=Bootstrap(u.y).w
            h=dict(split=split,mode=mode,n=len(u))
            for tag in m.index.unique("subset"):
                anchor=None
                z=[]
                for model in ("g01","ic"):
                    key="_".join([split,mode,tag,"state",model])
                    x=store[key+"_D"].astype(float)
                    y=store[key+"_anchor"].astype(float)
                    require((anchor is None or np.array_equal(anchor,y)) and len(x)==len(u)==len(y)
                            and np.isfinite(x+y).all(),"Invalid anchor")
                    anchor=y
                    val=safe_corr(x,y)
                    observed=m.loc[(split,mode,tag,model)]
                    require(np.isclose(val,observed.matched_rho,atol=1.e-9,equal_nan=True),
                            "Rank mismatch")
                    v=samples(weights,x,y)
                    z.append(np.r_[val,v])
                    counts.append(dict(**h,arm=tag,model=model,distinct=len(np.unique(x)),
                                zeros=int((x==0).sum()),sd=x.std(),positive=int((x>0).sum()),
                                **rank_estimate("rho",val,v)))
                delta=z[0]-z[1]
                gaps.append(dict(**h,arm=tag,**rank_estimate("gap",delta[0],delta[1:])))
                results.append(((split,mode,tag),delta))
    vals=dict(results)
    contrasts=[]
    for (split,mode,tag),a in results:
        for other in (["baseline","keep"+tag[-1],"post"+tag[-1]] if tag.startswith("drop")
                      else [] if tag=="baseline" else ["baseline"]):
            delta=a-vals[(split,mode,other)]
            contrasts.append(dict(split=split,mode=mode,other_mode=mode,left=tag,right=other,
                             **rank_estimate("delta",delta[0],delta[1:])))
        if split=="test" and mode=="refit":
            delta=a-vals[(split,"frozen",tag)]
            contrasts.append(dict(split=split,mode=mode,other_mode="frozen",left=tag,right=tag,
                             **rank_estimate("delta",delta[0],delta[1:])))
    out=args.out/"periods"
    write_tables(out,dict(gaps=gaps,differences=contrasts,diagnostics=counts))
    as_json(out/"receipt.json",dict(input=sha(d/"receipt.json"),audit=sha(root/"receipt.json"),
        computation=sha(__file__),clusters=5000,hashes={f.name:sha(f) for f in out.glob("*.csv")}))
    print("VERIFIED",len(gaps),len(contrasts),len(counts))


if __name__=="__main__":
    run(parser().parse_args())
