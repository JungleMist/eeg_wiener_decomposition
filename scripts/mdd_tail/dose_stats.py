"""Expose frozen 12-second-path, full-duration, stable fits to a terminal timing series.

Refuse to score the modified arms until the independent replay of observed
and response-subtracted features matches all held-out rows. This uses no
trained object from the original, unrecoverable historical XGBoost jobs.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from scripts.icunet_pair.protocol import NAMES,require,order_check,as_json,sha
from scripts.icunet_pair.study import write_tables
from scripts.icunet_pair.statistics import est
from . import dose,legacy_fit as fit,importance
from .cohort import Cohort
from .conditional import check,wins
from .inventory import parser
from .legacy_features import BANDS

KEYS=(*dose.BANKS,"g0.1_combo")
EARLY,LATE=dose.TAGS[2],dose.TAGS[-1]


def prepare(args):
    d,a,q=dose.read(args)
    all_rows,z,contract,signature,_=fit.verify(args)
    ix=all_rows.index[all_rows.fold==0].to_numpy()
    require(np.array_equal(all_rows.id[ix],d.id),"Changed row order")
    for j,key in enumerate(dose.TAGS[:2]):
        require(np.array_equal(z[key+"_X"][ix][:,dose.SELECT],a["features"][:,j]) and
                np.allclose(z[key+"_share"][ix,dose.G].mean(1),a["share"][:,j],
                            rtol=1.e-12,atol=1.e-14) and
                np.array_equal(z[key+"_diag"][ix],a["diag"][:,j]),
                "Reference waveforms do not reproduce the frozen input")
    root=args.out/"legacy/models"
    ref=check(args.out/"arch_summary")
    require(ref["inputs"]==signature and ref["individual"]==sha(root/"measured.npz"),
            "Original model results changed")
    m=json.loads((root/"sealed.json").read_text())
    require(m["sig"]==signature and m["contract"]==contract and
        [fit.recover(root,k,signature) for k in fit.keys()]==m["checks"],"Model mismatch")
    return d,a,q,root,all_rows,z


def forward(root,all_rows,z,d,a,pop,k,f):
    from xgboost import XGBClassifier
    import shap
    p=fit.location(root,(pop.state,f,"full",k))
    tr,te=fit.selectors(all_rows,pop.state,f)
    use=all_rows.fold.to_numpy()[te]==0
    banks=list(dose.BANKS[1:]) if k=="g0.1_combo" else [k]
    cols=[dose.BANKS.index(b) for b in banks]
    saved=np.load(p/"values.npz",allow_pickle=False)
    order_check(saved["banks"],banks)
    order_check(saved["names"],NAMES)
    require(np.array_equal(saved["tr"],tr) and np.array_equal(saved["te"],te)
            and np.array_equal(all_rows.id.to_numpy()[te[use]],d.id.to_numpy()[pop.index]),
            "Changed train/test split")
    scaler=StandardScaler().fit(fit.matrix(z,"full",k)[tr])
    require(np.array_equal(scaler.mean_,saved["mean"]) and
            np.array_equal(scaler.scale_,saved["scale"]),"Scaler drift")
    clf=XGBClassifier(device="cpu",n_jobs=1)
    clf.load_model(p/"model.ubj")
    clf.set_params(device="cpu",n_jobs=1)
    b=clf.get_booster()
    cfg=json.loads(b.save_config())["learner"]["generic_param"]
    require(cfg["device"]=="cpu" and int(cfg["nthread"])==1 and b.num_boosted_rounds()==100,
            "Incorrect device")
    # Preserve the recorded bank ordering including S then C in the joint model.
    v=np.concatenate([a["features"][pop.index,:,j,:] for j in cols],axis=2)
    n,vary,m=v.shape
    x=scaler.transform(v.reshape(-1,m))
    p=clf.predict_proba(x)[:,1].reshape(n,vary)
    score=clf.predict(x,output_margin=True).reshape(n,vary)
    ex=shap.TreeExplainer(b)
    require(ex.feature_perturbation=="tree_path_dependent","Wrong SHAP mode")
    phi=np.asarray(ex.shap_values(x,check_additivity=True),float).reshape(n,vary,m)
    err=abs(phi.sum(2)+float(ex.expected_value)-score).max()
    require(err<1.e-4 and np.allclose(p,expit(score),atol=1.e-6),"Invalid signed attributions")
    for j,t in enumerate(("full","remove")):
        require(np.array_equal(p[:,j],saved[t+"_p"][use]) and
                np.array_equal(score[:,j],saved[t+"_margin"][use]) and
                np.array_equal(phi[:,j],saved[t+"_phi"][use]),"Frozen replay disagrees")
    saved.close()
    return (p,score,phi),dict(state=pop.state,fold=f,condition=k,max_error=err,exact=2,
                         exposed=n*vary,device="cpu",threads=1)


def interventions(values,y):
    """All-person exposures plus two explicit label-defined stress tests, never test performance."""
    e=values[:,2];l=values[:,-1]
    assign=np.where(y==1,e,l)
    reverse=np.where(y==1,l,e)
    return {"mdd_early_control_late":assign,"mdd_late_control_early":reverse}


def run(args):
    d,a,q,root,all_rows,z=prepare(args)
    dest=args.out/"dose"
    rows=[];effects=[];checks=[];power=[];shifts=[];stress=[];signal=[];cache={}
    for s in ("ec","eo"):
        pop=Cohort(d,s,"test")
        y=pop.y
        h=pop.avg(a["share"][pop.index])
        volts=pop.avg(a["peak"][pop.index])
        for j,t in enumerate(dose.TAGS):
            signal.append(dict(**pop.meta,tag=t,median_peak_uv=np.median(volts[:,j]),
                        median_control=np.median(volts[y==0,j]),median_mdd=np.median(volts[y==1,j])))
        for band_index,band in enumerate(BANDS):
            v=h[:,:,band_index]
            cache[s+"_"+band]=v
            maps={tag:v[:,j] for j,tag in enumerate(dose.TAGS)}
            for tag,g in {**maps,**interventions(v,y)}.items():
                x,bs=pop.gap(g)
                power.append(dict(**pop.meta,band=band,tag=tag,**est("gap",x,bs),
                                  mean=g.mean(),control_mean=g[y==0].mean(),mdd_mean=g[y==1].mean()))
            delta=v[:,2]-v[:,-1]
            shifts.append(dict(**pop.meta,band=band,**pop.boot.mean("early_minus_late",delta),
                             upward=int((delta>0).sum()),delta_mdd=delta[y==1].mean(),
                             delta_control=delta[y==0].mean()))
        for k in KEYS:
            averages=None
            for f in range(1,11):
                v,audit=forward(root,all_rows,z,d,a,pop,k,f)
                checks.append(audit)
                if averages is None:averages=[np.zeros_like(x,dtype=float) for x in v]
                for subtotal,x in zip(averages,v):
                    subtotal+=x
            pred,margin,phi=[pop.avg(v/10) for v in averages]
            for u,label in zip((pred,margin,phi),("p","margin","signed")):
                cache[s+"_"+k+"_"+label]=u
            prefix=dict(**pop.meta,condition=k)
            for j,tag in enumerate(dose.TAGS):
                p=pred[:,j]
                r,_,_=pop.empirical(p)
                require(abs(r["auc"]-wins(p[y==1],p[y==0]).mean())<1.e-12,"Score order drift")
                rows.append(dict(**prefix,tag=tag,**r,**pop.boot.mean("probability",p),
                           control_mean=p[y==0].mean(),mdd_mean=p[y==1].mean(),positive=(p>=.5).sum()))
            for tag,x in interventions(pred,y).items():
                val,bs=pop.boot.auc(x)
                stress.append(dict(**prefix,tag=tag,**est("ordering",val,bs)))
            delta=pred[:,2]-pred[:,-1]
            score=margin[:,2]-margin[:,-1]
            inc=phi[:,2]-phi[:,-1]
            require(abs(inc.sum(1)-score).max()<2.e-4,"Failure of attribution additivity")
            rec=dict(**prefix,**pop.boot.mean("d_probability",delta),**pop.boot.mean("d_margin",score),
                   up=int((delta>0).sum()),same=int((delta==0).sum()),
                   up_cross=int(((pred[:,2]>=.5)&(pred[:,-1]<.5)).sum()),
                   down_cross=int(((pred[:,2]<.5)&(pred[:,-1]>=.5)).sum()),
                   monotonic=int((np.diff(pred[:,2:],axis=1)<=0).all(1).sum()),
                   d_mdd=delta[y==1].mean(),d_control=delta[y==0].mean(),
                   **pop.boot.mean("bank1",inc[:,:333].sum(1)))
            if k=="g0.1_combo":
                rec.update(pop.boot.mean("bank2",inc[:,333:].sum(1)))
            for name,mask in importance.MASKS.items():
                rec.update(pop.boot.mean(name,inc[:,np.tile(mask,inc.shape[1]//333)].sum(1)))
            effects.append(rec)
            print("VERIFIED",s,k,len(checks),flush=True)
    private=args.out/"private/delay"/q["sig"]
    np.savez_compressed(private/"values.npz",**cache)
    status=a["diag"][:,:,:,0]
    write_tables(dest,dict(metrics=rows,sensitivity=effects,checks=checks,
                label_stress=stress,power=power,power_shift=shifts,signal=signal,
                coverage=pd.read_csv(private/"coverage.csv")))
    as_json(dest/"receipt.json",dict(values=sha(private/"values.npz"),code=sha(__file__),
            legacy=sha(args.out/"arch_summary/receipt.json"),sealed=sha(private/"sealed.json"),
            input=q["sig"],source=sha(dose.__file__),trials=len(rows),models=len(checks),lags=dose.DELAYS,
            group_checks=int(status.size*4//22),targets=int(status.size),below=int((status==1).sum()),
            repaired=int((status==2).sum()),bins=q["bins"],clusters=5000,
            error=float(max(t["max_error"] for t in checks)),
            hashes={p.name:sha(p) for p in dest.glob("*.csv")}))
    print("SEALED",len(checks),len(rows))


if __name__=="__main__":
    run(parser().parse_args())
