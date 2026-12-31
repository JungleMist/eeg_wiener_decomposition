"""Evaluate a technical partition of the exact historical three-cohort sample.

No EEG fitting, clustering, clustering-model reconstruction or class
optimization. Membership in the tabulated connectivity result is *unknown*
where only its published confusion counts survive.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score

from scripts.icunet_pair.protocol import CH,order_check,sha,as_json,require,group_check
from scripts.icunet_pair.study import write_tables
from .conditional import check
from .historical import source
from .inventory import parser


def ari_of_counts(a):
    a=np.asarray(a,dtype=np.int64)
    require((a>=0).all() and a.sum()>1,"Invalid joint counts")
    def pairs(c):
        return (c*(c-1)).sum()/2
    expected=pairs(a.sum(0))*pairs(a.sum(1))/pairs(a.sum())
    denominator=.5*(pairs(a.sum(0))+pairs(a.sum(1)))-expected
    i,j=np.nonzero(a)
    x=np.repeat(i,a[i,j]);y=np.repeat(j,a[i,j])
    direct=adjusted_rand_score(x,y)
    require(denominator>0 and abs((pairs(a)-expected)/denominator-direct)<1.e-12,
            "Contingency ARI mismatch")
    return direct


def assign(r):
    """First group by original format, then the largest gap in EDF median derivative times."""
    g=r.groupby("pid",sort=True)
    require(g.source.nunique().eq(1).all() and g.rate.nunique().eq(1).all()
            and (r.source.eq("bdf")==r.rate.eq(500)).all(),"Mixed input format")
    u=g.agg(fmt=("source","first"),seconds=("seconds","median"),
            when=("jump_s","median"),strong=("ok","min"),visits=("id","size"))
    edf=u.fmt.eq("edf")
    t=np.sort(u.loc[edf,"when"].to_numpy())
    require(np.isfinite(t).all() and u.loc[~edf,"when"].isna().all(),"Partial time coverage")
    i=int(np.argmax(np.diff(t)))
    cut=(t[i]+t[i+1])/2
    u["group"]=np.where(~edf,"bdf",np.where(u.when<cut,"early_edf","late_edf"))
    u["duration"]=np.where(~edf,"bdf",np.where(u.seconds>120,"long_edf","short_edf"))
    return u,dict(cut=float(cut),left=float(t[i]),right=float(t[i+1]))


def result(name,x,y,subset):
    a=np.asarray(x);b=np.asarray(y)
    ari=adjusted_rand_score(a,b)
    v=pd.crosstab(a,b)
    require(abs(ari-ari_of_counts(v))<1.e-12,"Unexpected metric")
    return dict(partition=name,subset=subset,n=len(a),ari=ari,
            nmi=normalized_mutual_info_score(a,b),purity=v.max(axis=0).sum()/len(a))


def run(args):
    d=args.out
    df=source(args)
    pre=json.loads((d/"preflight.json").read_text())
    order_check(pre["layout"])
    require(pre["gate_configuration"]==group_check(),"Source layout mismatch")
    saved=check(d/"dependents")
    path=d.parent/"tdbrain_clustering"
    hist=path/"labels_recording.csv"
    require(sha(hist)==saved["original_metrics"]["tdbrain_clustering/labels_recording.csv"]
            and sha(d/"private/preflight.csv")==pre["sha_manifest"],"Selected recordings changed")
    order_check(json.loads((path/"features/fingerprint.json").read_text())["params"]["channels"])
    v=pd.read_csv(hist)
    subjects=pd.read_csv(path/"labels_subject.csv").set_index("subject").sort_index()
    r=pd.read_csv(d/"private/preflight.csv").query("state=='ec'")
    t=v[["subject","session","cohort","n_good"]].merge(r,left_on=["subject","session"],
                  right_on=["pid","session"],validate="one_to_one",suffixes=("","_src"))
    require(len(t)==len(v)==1129 and (t.valid==t.total).all() and t.source.value_counts().to_dict()==
          {"bdf":600,"edf":529} and t.groupby("pid").cohort.nunique().eq(1).all()
          and t.n_good.ge(5).all(),"Wrong format checks or sample")
    loc=df.query("state=='ec'").set_index("id")
    t["jump_s"]=t.id.map(loc.jump_s)
    t["ok"]=t.id.map(loc.strong).eq(True)
    u,bound=assign(t)
    phen=t.groupby("pid").cohort.first()
    require(np.array_equal(subjects.index,u.index) and np.array_equal(subjects.cohort,phen)
            and np.array_equal(subjects.n_recordings,u.visits)
            and len(u)==1040 and u.fmt.eq("bdf").eq(phen=="Non-MDD").all(),
            "Participants or visits changed")
    u["phenotype"]=phen
    composition=pd.crosstab(u.group,phen).reset_index()
    actual=pd.read_csv(path/"connectivity_composition.csv")
    published=actual[["Control","MDD","Non-MDD"]].to_numpy()
    ref=pd.read_csv(path/"connectivity_sensitivity.csv")
    ref=ref.query("level=='subject' & condition=='0.02_coherent' & mode=='connectivity_only'").iloc[0]
    require(len(actual)==3 and (actual.condition=="0.02_coherent").all() and
           np.array_equal(published.sum(0),[174,314,552]) and
           abs(ari_of_counts(published)-ref.three_ari)<1e-10,"Historical connectivity results changed")
    scores=[];comparison=[]
    edf=u.fmt=="edf"
    for tag,sub in (("all",u),("edf",u[edf]),("single_strong_edf",u[edf&u.visits.eq(1)&u.strong])):
        if tag=="all":
            scores.append(result("format",sub.phenotype,sub.fmt,tag))
        for mode in ("group","duration"):
            scores.append(result(mode,sub.phenotype,sub[mode],tag))
        for k in ["raw","0.02_coherent","0.05_coherent","0.1_coherent"]:
            lab=subjects.loc[sub.index,k+"__spectral__k3"]
            scores.append(result(k+"_all_block",sub.phenotype,lab,tag))
            comparison.append(result(k+"_all_block",sub.group,lab,tag))
    scores.append(dict(partition="0.02_coherent_conn",subset="all",n=1040,
                        ari=ari_of_counts(published),nmi=ref.three_nmi,purity=ref.three_purity))
    scores.append(dict(partition="0.02_coherent_conn",subset="edf",n=488,
                        ari=ari_of_counts(published[:,:2]),purity=published[:,:2].max(1).sum()/488))
    # Sharp bounds. Only the 20 early controls can be split between the two
    # clusters with controls. No individual assignment can be inferred.
    require(np.array_equal(published,[[27,293,0],[0,0,550],[147,21,2]]) and
            np.array_equal(composition.set_index("group").loc[
                ["early_edf","late_edf","bdf"],["Control","MDD","Non-MDD"]],
                [[20,314,0],[154,0,0],[0,0,552]]),"Different overlap, recalculate bounds")
    bounds=[]
    for overlap in range(21):
        counts=np.array([[293+overlap,27-overlap,0],[0,0,550],[41-overlap,127+overlap,2]])
        bounds.append(dict(early_controls_in_mdd_cluster=overlap,
                         ari_vs_technical_all=ari_of_counts(counts),
                         ari_vs_technical_edf=ari_of_counts(counts[:,:2])))
    out=d/"technical_groups"
    write_tables(out,dict(metrics=scores,technical_composition=composition,
         historical_composition=actual,technical_overlap_bounds=bounds,block_alignment=comparison))
    inputs=[hist,path/"labels_subject.csv",path/"features/fingerprint.json",path/"connectivity_composition.csv",
        path/"connectivity_sensitivity.csv",d/"preflight.json",d/"localization.json"]
    as_json(out/"receipt.json",dict(code=sha(__file__),inputs={p.name:sha(p) for p in inputs},
          **bound,recordings=len(t),grid="largest EDF gap",bdf_people=int((~edf).sum()),
          edf_people=int(edf.sum()),hashes={p.name:sha(p) for p in out.glob("*.csv")}))
    print("CHECKED",len(u),bound)


if __name__=="__main__":
    run(parser().parse_args())
