"""Attribution changes and sensitivity of performance to EDF voltage grid and masking."""
from __future__ import annotations
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scripts.icunet_pair.protocol import CH,NAMES,order_check,require,sha,as_json
from scripts.icunet_pair.statistics import est
from scripts.icunet_pair.study import write_tables
from . import lattice_fit,legacy_fit as fit,cohort,importance
from .cohort import Cohort,diff
from .lattice import ARMS,BANKS,PHASES
from .legacy_features import BANDS
from .legacy_wave import CONDITIONS
from .inventory import parser


def signal(a,df):
    effect=a["effect"];keep=a["keep"]
    ec=df[df.state=="ec"].reset_index(drop=True)
    require(np.array_equal(df.index[df.state=="ec"],ec.index) and len(ec)==534,"Changed data order")
    rows=[];mask=[];detail=[]
    for i,name in enumerate(("classifier","cluster","native")):
        u=keep[:,i]
        mask.append(dict(method=name,n=len(u),kept=int(u.sum()),retained=int((u.sum(1)>=5).sum()),
              sha=sha256(np.packbits(u,axis=None).tobytes()).hexdigest()))
        for diagnosis in (0,1,"all"):
            selected=ec.strong.to_numpy()&(u.sum(1)>=5)
            if diagnosis!="all":
                selected&=ec.diagnosis.to_numpy()==diagnosis
            for j,bank in enumerate(BANKS):
                x=effect[selected,i,j]
                use=u[selected]
                v=x[:,0]
                rel=v/np.maximum(x[:,1],1e-10)
                for start,stop in ((0,27),(27,28),(28,29),(29,30)):
                    ok=use[:,start:stop]
                    data=v[:,start:stop][ok]
                    ratios=rel[:,start:stop][ok]
                    if len(data)==0:continue
                    rows.append(dict(method=name,diagnosis=diagnosis,bank=bank,start=4*start,stop=4*stop,
                        eligible=len(v),n=len(data),median=np.median(data),p95=np.quantile(data,.95),
                        gt01=(data>.1).sum(),gt1=(data>1).sum(),gt10=(data>10).sum(),
                        relative=np.median(ratios),relative_gt10=(ratios>.10).sum()))
                v1=v.copy();v1[~use]=0
                detail.append(dict(method=name,diagnosis=diagnosis,bank=bank,n=len(v1),
                    affected=(v1.max(1)>1).sum(),earlier=(v1[:,:29].max(1)>1).sum(),
                    before108=(v1[:,:27].max(1)>1).sum()))
    return dict(perturbation=rows,affected=detail,mask_proof=mask)


def resolution(a,df):
    scores=[];summary=[];shares=[]
    for s in ("ec","eo"):
        pop=Cohort(df,s,"all")
        for j,g in enumerate(PHASES):
            for b,band in enumerate(BANDS):
                result={}
                for level,arm in enumerate(ARMS):
                    x=pop.avg(a["share"][pop.index,level,j,:,b]).mean(1)
                    gap,bs=pop.gap(x)
                    result[arm]=(x,gap,bs)
                x,gap,bs=result["precision"]
                for arm,(y,z,t) in result.items():
                    shares.append(dict(state=s,phase=g,band=band,arm=arm,
                                **est("gap",z,t),**est("change",z-gap,t-bs),mean_abs=np.mean(abs(y-x))))
        for part in ("dev","test","all"):
            w=Cohort(df,s,part)
            v=a["measure"][w.index]
            for k,bank in enumerate(BANKS[1:]):
                for tag,sample in (("header",v[:,k,0]),("center",v[:,k,0]*v[:,k,6]),("early",v[:,k,1])):
                    auc,dist=w.boot.auc(w.avg(sample))
                    scores.append(dict(**w.meta,bank=bank,measurement=tag,**est("auc",auc,dist)))
                if part=="all":
                    for y in (0,1):
                        z=v[w.y[w.code]==y,k]
                        summary.append(dict(state=s,bank=bank,diagnosis=y,n=len(z),grid=np.median(z[:,0]),
                            short=np.median(z[:,1]),ratio=np.median(z[:,0]/z[:,1]),
                            relative=np.median(z[:,2]),relative95=np.quantile(z[:,2],.95),
                            shortened=np.median(z[:,3]),different_values=int(z[:,4].sum()),
                            different_banks=int((z[:,4]>0).sum()),outside=int(z[:,5].sum()),
                            visible=int((z[:,6]==1).sum()),hits_rail=int(z[:,7].sum()),
                            tail_span=np.median(z[:,8]),max_error=z[:,9].max()))
    return dict(spacing_auc=scores,resolution=summary,share_sensitivity=shares)


def model_tables(df,root):
    scores=[];delta=[];attribution=[];people={}
    for state in ("ec","eo"):
        groups=[Cohort(df,state,t) for t in ("dev","test")]
        for k,banks in CONDITIONS.items():
            grid={}
            for arm in ARMS if k!="raw" else ("precision",):
                p=np.zeros(len(df))
                mass=np.zeros((len(df),333*len(banks)))
                count=np.zeros(len(df),int)
                for f in range(1,11):
                    tr,te=fit.selectors(df,state,f)
                    folder=fit.location(root,(state,f,arm,k))
                    with np.load(folder/"values.npz",allow_pickle=False) as z:
                        order_check(z["names"],NAMES);order_check(z["banks"],[BANKS[j] for j in banks])
                        require(np.array_equal(tr,z["tr"]) and np.array_equal(te,z["te"]) and
                                np.array_equal(z["labels"],df.diagnosis[te]),"Bad fold membership")
                        m=z[arm+"_margin"]
                        phi=z[arm+"_phi"]
                        prob=z[arm+"_p"]
                        require(np.allclose(expit(m),prob,atol=1.e-6) and
                                abs(phi.sum(1)+float(z[arm+"_base"])-m).max()<1.e-4,"Additivity error")
                        count[te]+=1
                        mass[te]+=abs(phi)
                        p[te]+=prob
                for w in groups:
                    n=10 if w.split=="test" else 1
                    require((count[w.index]==n).all(),"Wrong repetition count")
                    prediction=w.avg(p[w.index]/n)
                    r=w.empirical(prediction)
                    grid[arm,w.split]=(*r,prediction)
                    scores.append(dict(**w.meta,arm=arm,condition=k,**r[0]))
                    u,_=importance.masses(w.avg(mass[w.index]/n),[BANKS[j] for j in banks])
                    attribution.append(dict(**w.meta,arm=arm,condition=k,**u))
                    people["_".join((state,w.split,k,arm))]=prediction
            if k=="raw":continue
            for l,h in (("export_grid","precision"),("early_grid","precision"),("export_grid","early_grid")):
                for w in groups:
                    delta.append(dict(**w.meta,left=l,right=h,condition=k,
                                      **diff(grid[l,w.split],grid[h,w.split])))
            print("VERIFIED",state,k,flush=True)
    return dict(metrics=scores,contrasts=delta,importance=attribution),people


def run(args):
    df,a,info,sig,gates=lattice_fit.preflight(args)
    root=args.out/"lattice/models"
    output=args.out/"independent"
    receipt=json.loads((root/"seal.json").read_text())
    require(receipt["sig"]==sig and receipt["contract"]==info and receipt["audit"]==sha(root/"gates.csv")
            and receipt["checks"]==[fit.recover(root,k,sig) for k in lattice_fit.KEYS],"Modified fit receipt")
    evidence=signal(a,df)
    details=resolution(a,df)
    report,people=model_tables(df,root)
    changes=[]
    for i,j,b,c,w in np.argwhere(a["flats"][:,2]&~a["flats"][:,0]):
        changes.append(dict(state=df.state.iloc[i],arm=ARMS[j],bank=BANKS[b],channel=CH[c],
                            start_s=int(4*w),end_s=int(4*w+4),step_uv=a["measure"][i,b-1,j-1],
                            kind="exact_two_code_period"))
    np.savez_compressed(root/"scores.npz",**people)
    checks=[dict(state=c["job"][0],fold=c["job"][1],arm=c["job"][2],condition=c["job"][3],
               error=c["max_error"],device=c["device"],threads=c["threads"],rounds=c["rounds"],
               model=c["hashes"]["model.ubj"],values=c["hashes"]["values.npz"]) for c in receipt["checks"]]
    write_tables(output,{**report,**details,**evidence,"checks":checks,"gates":gates,
                "decimation":pd.DataFrame(changes,columns=["state","arm","bank","channel",
                                  "start_s","end_s","step_uv","kind"]),
                "coverage":pd.read_csv(root.parent/"coverage.csv")})
    as_json(output/"receipt.json",dict(fits=len(checks),contract=info,code=sha(__file__),clusters=5000,
        cohort=sha(cohort.__file__),importance=sha(importance.__file__),individual=sha(root/"scores.npz"),
        max_error=max(r["error"] for r in checks),hashes={f.name:sha(f) for f in output.glob("*.csv")}))
    print("SEALED",len(checks),len(report["metrics"]))


if __name__=="__main__":
    run(parser().parse_args())
