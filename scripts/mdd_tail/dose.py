"""Counterfactual delay of the last step on the 12 s historical processing path.

Only the final decomposition block can see the changed samples. Resample all
120 s anew. Recompute both the observed input and the response-subtracted
input independently, to be cross-checked before reading the frozen models.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import monotonic

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from scripts.icunet_pair.protocol import CH,NAMES,require,order_check,group_check,as_json,sha
from scripts.icunet_pair.features import profile
from . import legacy_features as lf,legacy_wave as lw,legacyproof,steps,native
from .inventory import parser

# Delays from the 120 s cutoff in ms. The endpoints are empirical medians.
DELAYS=(16,80,160,320,450,578)
TAGS=("full","remove",*["ms"+str(i) for i in DELAYS])
BANKS=("raw","g0.1_specific","g0.1_coherent")
SELECT=[lw.BANKS.index(v) for v in BANKS]
G=lw.PHASES.index("g0.1")


def sources(args):
    require(args.server,"Use the 3090 CPU environment")
    records,_,sig=lf.read_rows(args)
    held=records[records.fold==0].reset_index(drop=True)
    require(len(held)==213 and held.pid.nunique()==99 and held.strong.all() and
           len(held[held.state=="ec"])==107 and group_check()["targets"]==22,
            "Not the verified historical holdout")
    spec=dict(prepared=sig,code=sha(__file__),delays=DELAYS,layout=BANKS,keys=TAGS)
    return held,sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()


def signals(x,fields,dc):
    """All paths return volts. Do not pad the data going into the classifier."""
    require(x.shape in ((22,30000),(22,30250)) and steps.fit_criteria(fields) and
           np.isfinite(x).all(),"The terminal response is unsupported")
    base=steps.remove(x,fields,dc)[:,:30000]
    template=steps.fit_all_channels(x,fields,dc)
    j=int(np.argmax(abs(dc)))
    amplitude=template[:,j]/dc[j]
    require(np.allclose(amplitude[:,None]*dc,template,atol=1.e-15,rtol=1.e-12)
            and np.array_equal(x[:,:28000],base[:,:28000]),"Unexpected intervention")
    yield x[:,:30000]
    yield base
    for delay in DELAYS:
        lag=500-delay//2
        y=base.copy()
        y[:,113*250:]+=amplitude[:,None]*steps.library()[lag-1,:7*250]
        require(np.array_equal(y[:,:113*250],base[:,:113*250]),"Background change")
        if x.shape[1]==30250 and fields["lag_500"]==lag:
            require(np.max(abs(y-x[:,:30000]))<1e-12,"Failure to restore the original samples")
        yield y


def calculation(row):
    r,original=legacyproof.source(row)
    fields,_,dc,_=steps.locked_fit(r.x)
    require(fields["lag_500"]==row["lag_500"] and steps.fit_criteria(fields),"Timing drift")
    x=r.x*1.e-6
    x[:,:30000]=original
    earlier=[lw.block(original[:,max(0,k*lw.EPOCH-lw.HALF):(k+1)*lw.EPOCH+lw.HALF])
             for k in range(9)]
    rows=[];repairs=[]
    for variant,(tag,raw) in enumerate(zip(TAGS,signals(x,fields,dc),strict=True)):
        native.waveform(raw,250,CH)
        require(np.array_equal(raw[:,:109*250+125],original[:,:109*250+125]),"Context change")
        work=earlier+[lw.block(raw[:,-lw.EPOCH-lw.HALF:])]
        diag=np.stack([o[2] for o in work],axis=2)
        retry=[(i,*z) for i,b in enumerate(work) for z in b[3]]
        if tag=="full":
            _,events=legacyproof.confirm(row,raw,diag,lw.combine(work,0))
            require(all(e["reason"] in ("quantized","gated","numerical") for e in events),
                    "Unknown historical constants")
        v,masks=lw.assess(raw,lw.combine(work,1),diag,retry,250)
        repairs.extend([(variant,*v) for v in retry])
        a=v[SELECT]*1.e6
        m=resample_poly(a,1,2,axis=-1).astype(np.float32)
        pre=masks[SELECT]
        post=np.ptp(m.reshape(3,22,30,500),axis=-1)==0
        require(not (post&~pre).any() and np.isfinite(m).all() and not post[:2].any() and
                (~post).any((1,2)).all(),"Unexplained degenerate channel")
        err=np.linalg.norm((m[0].astype(float)-m[1])-m[2])/np.linalg.norm(m[0])
        require(err<1.e-5,"Lost signal additivity")
        feat=np.stack([profile(u) for u in m])
        require(np.allclose(feat[:,5:198:9],m.astype(float).var(-1),rtol=2.e-5,atol=1.e-25),
                "Feature order drift")
        trace=abs(raw[:,116*250:]).max()*1e6
        rows.append(dict(pre=pre,post=post,diag=diag,features=feat,peak=trace,
                     share=lf.spectral(resample_poly(v*1.e6,1,2,axis=-1).astype(np.float32))[0][G].mean(0),
                     error=err))
    return {**{key:np.stack([q[key] for q in rows]) for key in rows[0]},
            "repairs":np.asarray(repairs,dtype=float).reshape(-1,8)}


def validate(z):
    n=len(TAGS)
    require(z["features"].shape==(n,3,333) and z["pre"].shape==z["post"].shape==(n,3,22,30)
           and z["share"].shape==(n,5) and z["diag"].shape==(n,4,5,10,22)
           and all(np.isfinite(a).all() for a in z.values()) and (z["error"]<1.e-5).all()
           and not z["pre"][:,:2].any() and not (z["post"]&~z["pre"]).any()
           and (~z["post"]).any((2,3)).all(),"Invalid input cache")
    status=z["diag"][:,:,0]
    require(np.isin(status,[0,1,2]).all() and np.array_equal(status==1,z["diag"][:,:,1]<.15)
        and np.array_equal(status[:,:,:9],np.broadcast_to(status[:1,:,:9],status[:,:,:9].shape))
        and set(map(tuple,np.argwhere(status==2)))=={tuple(map(int,a[[0,2,1,3]])) for a in z["repairs"]}
        and all(u>50 and w>1.e-4 and r<=50 for *_,u,w,r in z["repairs"]),
        "Unresolved replay status")


def work(job):
    row,root,sig=job
    p=root/(row["id"]+".npz");note=p.with_suffix(".json")
    if not note.exists():
        data=calculation(row)
        validate(data)
        f=p.with_suffix(".stage.npz")
        np.savez_compressed(f,**data,tag=TAGS,names=NAMES,channels=CH,banks=BANKS,
            key=row["id"],source=row["sha"],sig=sig)
        f.replace(p)
        as_json(note,dict(sig=sig,sha=sha(p)))
    h=json.loads(note.read_text())
    require(sha(p)==h["sha"] and h["sig"]==sig,"Modified voltage intervention")
    with np.load(p,allow_pickle=False) as a:
        order_check(a["channels"]);order_check(a["banks"],BANKS);order_check(a["names"],NAMES)
        order_check(a["tag"],TAGS)
        require(str(a["sig"])==sig and str(a["key"])==row["id"] and str(a["source"])==row["sha"],
                "Incorrect linkage")
        z={k:a[k] for k in ["features","pre","post","diag","share","peak","error","repairs"]}
    validate(z)
    return z,h["sha"]


def coverage(d,a):
    rows=[]
    for state,part in d.groupby("state"):
        for j,tag in enumerate(TAGS):
            for k,name in enumerate(BANKS):
                for step in ("pre","post"):
                    v=~a[step][part.index,j,k]
                    rows.append(dict(state=state,arm=tag,bank=name,stage=step,n=len(v),
                        subjects=part.pid.nunique(),denominator=v.size,nonflat=v.sum(),min_live=v.sum(1).min(),
                        present=22,missing=0,blank=(~v.any((1,2))).sum(),**dict(zip(CH,v.sum((0,2))))))
    return pd.DataFrame(rows)


def read(args):
    d,sig=sources(args)
    root=args.out/"private/delay"/sig
    q=json.loads((root/"sealed.json").read_text())
    require(q["sig"]==sig and all(sha(root/k)==v for k,v in q["hashes"].items()),"Stale inputs")
    with np.load(root/"pack.npz",allow_pickle=False) as z:
        order_check(z["channels"]);order_check(z["banks"],BANKS);order_check(z["names"],NAMES)
        order_check(z["tag"],TAGS)
        require(np.array_equal(z["ids"],d.id),"Delay order drift")
        a={k:z[k] for k in ["features","pre","post","diag","share","peak","error"]}
    pd.testing.assert_frame_equal(coverage(d,a),pd.read_csv(root/"coverage.csv"),check_dtype=False)
    require(a["features"].shape==(213,len(TAGS),3,333) and np.isfinite(a["features"]).all()
            and not a["pre"][:,:,:2].any() and (~a["post"]).any((3,4)).all()
            and (a["error"]<1.e-5).all(),"Invalid sealed delay data")
    return d,a,q


def run(args):
    d,sig=sources(args)
    path=args.out/"private/delay"/sig
    path.mkdir(parents=True,exist_ok=True)
    pick=d.groupby(["state","diagnosis"]).head(1) if args.smoke else d
    jobs=[(r,path,sig) for r in pick.to_dict("records")]
    rows=[];checks={};repairs=[];start=monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(content,h) in enumerate(pool.map(work,jobs)):
            rows.append(content);checks[jobs[i][0]["id"]]=h
            repairs.extend([(i,*values) for values in content["repairs"]])
            if i==0 or (i+1)%10==0 or i+1==len(jobs):
                print("VERIFIED",i+1,len(jobs),len(repairs),round(monotonic()-start,1),flush=True)
    if args.smoke:
        return
    z={k:np.stack([v[k] for v in rows]) for k in rows[0] if k!="repairs"}
    np.savez_compressed(path/"pack.npz",**z,tag=TAGS,names=NAMES,channels=CH,banks=BANKS,
                      ids=d.id.to_numpy(str))
    coverage(d,z).to_csv(path/"coverage.csv",index=False)
    as_json(path/"inputs.json",checks)
    np.save(path/"repairs.npy",np.array(repairs,float).reshape(-1,9),allow_pickle=False)
    as_json(path/"sealed.json",dict(sig=sig,bins=len(repairs),n=len(rows),code=sha(__file__),
            hashes={f:sha(path/f) for f in ("pack.npz","coverage.csv","inputs.json","repairs.npy")}))
    read(args)
    print("SEALED",len(d),len(repairs))


if __name__=="__main__":
    p=parser()
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
