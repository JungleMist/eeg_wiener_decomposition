"""Paired EC/EO timing and signed electrode patterns with a stratified shuffle control."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,require,sha,as_json,order_check
from scripts.icunet_pair.statistics import Bootstrap,est
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.study import write_tables
from .historical import source
from .inventory import parser


def normalized(x):
    y=x-x.mean(1,keepdims=True)
    den=np.linalg.norm(y,axis=1)
    require((den>0).all() and np.isfinite(y).all(),"Flat spatial profile")
    return y/den[:,None]


def metrics(p,X,label):
    u=X[p.ec.to_numpy()]
    v=X[p.eo.to_numpy()]
    a=normalized(u);b=normalized(v)
    y=p.diagnosis.to_numpy()
    actual=(a*b).sum(1)
    agreement=(np.sign(u)==np.sign(v)).mean(1)
    g=p.groupby(["diagnosis","early"],sort=True)
    n=len(y)
    m=np.zeros(n)
    for idx in g.indices.values():
        require(len(idx)>1,"No eligible control match")
        m[idx]=((a[idx]*b[idx].sum(0)).sum(1)-actual[idx])/(len(idx)-1)
    base=Bootstrap(y)
    rng=np.random.default_rng(7391)
    # Random cyclic shifts *of randomly reordered subjects* keep every donor unique and prevent self-matches.
    null=np.zeros(4999)
    for i in range(len(null)):
        alt=np.empty(n,int)
        for idx in g.indices.values():
            order=rng.permutation(idx)
            alt[order]=np.roll(order,1)
        null[i]=(a*b[alt]).sum()/n
    require(abs(m.mean()-null.mean())<.01,"Shuffling changed group composition")
    return dict(measure=label,n=n,mdd=y.sum(),control=n-y.sum(),matched_median=np.median(actual),
        matched_q05=np.quantile(actual,.05),matched_q95=np.quantile(actual,.95),same_sign=agreement.mean(),
        matched_min=actual.min(),gt95=(actual>.95).sum(),matched_mean=actual.mean(),other_mean=m.mean(),
        random_lo=np.quantile(null,.025),random_hi=np.quantile(null,.975),
        **base.mean("excess",actual-m),**est("median",np.median(actual),median_boot(base,actual)))


def median_boot(boot,v):
    order=np.argsort(v)
    w=np.rint(boot.w[:,order]*boot.n).astype(int).cumsum(1)
    left=(boot.n-1)//2+1;right=boot.n//2+1
    return (v[order[(w>=left).argmax(1)]]+v[order[(w>=right).argmax(1)]])/2


def run(args):
    ensure_cpu()
    r=source(args)
    d=args.out/"private"
    ec=r[r.paired&r.state.eq("ec")].sort_values(["pid","session"])
    eo=r[r.paired&r.state.eq("eo")].sort_values(["pid","session"])
    require(np.array_equal(ec.pid,eo.pid) and np.array_equal(ec.session,eo.session)
            and np.array_equal(ec.diagnosis,eo.diagnosis),"Paired visit drift")
    pairs=pd.DataFrame(dict(pid=ec.pid.values,session=ec.session.values,ec=ec.index,eo=eo.index,
        diagnosis=ec.diagnosis.values,early=ec.jump_s.values<120.1,early_eo=eo.jump_s.values<120.1,
        difference=abs(ec.jump_s.values-eo.jump_s.values),strong=ec.strong.values&eo.strong.values))
    c=pd.read_csv(d/"channels.csv")
    angles=c[c.model].pivot(index="id",columns="channel",values="jump_uv").loc[r.id,list(CH)]
    order_check(angles.columns)
    with np.load(d/"localization.npz",allow_pickle=False) as data:
        order_check(data["ch"])
        require(np.array_equal(data["ids"],r.id),"Trajectory misalignment")
        coef=data["dc"]
    # Prespecified index rule within this exploratory check: earliest joint strong fit per person.
    both=pairs[pairs.strong].drop_duplicates("pid",keep="first").reset_index(drop=True)
    vals=[metrics(both,z,k) for k,z in (("measured_signed_difference",angles.to_numpy()),
                                         ("fitted_offset",coef))]
    clock=[]
    for key,frame in [("all",pairs),("both_supported",pairs[pairs.strong]),
                      ("one_per_person",both)]:
        clock.append(dict(subset=key,visits=len(frame),people=frame.pid.nunique(),
            same_clock=int(frame.early.eq(frame.early_eo).sum()),difference=frame.difference.median(),
            p90=frame.difference.quantile(.90),p95=frame.difference.quantile(.95),
            same_step_4ms=int((frame.difference<=.0040001).sum())))
    out=args.out/"spatial"
    write_tables(out,dict(electrodes=vals,time=clock))
    as_json(out/"receipt.json",dict(code=sha(__file__),source=sha(args.out/"localization.json"),
          shuffle=4999,clusters=5000,hashes={p.name:sha(p) for p in out.glob("*.csv")}))
    print(pd.DataFrame(vals).round(5).to_string(index=False))
    print(pd.DataFrame(clock).round(5).to_string(index=False))


if __name__=="__main__":
    run(parser().parse_args())
