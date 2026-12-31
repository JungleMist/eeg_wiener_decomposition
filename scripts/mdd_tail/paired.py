"""Same subjects, same split, interventions before any paired-study transform."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import monotonic
import numpy as np
import pandas as pd
from scripts.icunet_pair import separate,features
from scripts.icunet_pair.design import PRIMARY
from scripts.icunet_pair.protocol import (ALL,CH,NAMES,HZ,STEP,group_check,map_channels,as_json,require,sha)
from scripts.icunet_pair.features import profile,powers
from scripts.icunet_pair.source import ensure_cpu
from . import engine,native,steps
from .inventory import parser,checked_files

ARMS={"subtract":(0,120),"drop4":(0,116),"keep4":(4,120),"drop8":(0,112),"keep8":(8,120)}
POST={"post4":(0,116),"post8":(0,112)}
DURATIONS={"baseline":(0,120),**ARMS,**POST}
BIX=[ALL.index(b) for b in PRIMARY]
JOINED={}


def references(args):
    ensure_cpu()
    table,_=checked_files(args)
    baseline=args.prior
    rows,info,sig,_=separate.check_audit(baseline)
    quality=baseline/"recheck"/"outputs/quality"
    q=json.loads((quality/"quality.json").read_text())
    for name in ("coverage","groups","numeric"):
        require(sha(quality/(name+".csv"))==q[name+"_sha"]==sha(baseline/"outputs/quality"/(name+".csv")),
                "Changed reference QC "+name)
    require(q["pre_gate"]==group_check() and not q["nonfinite_features"],"Incorrect baseline checks")
    df,a,new=features.read_pack(baseline/"recheck")
    d=baseline/"outputs"
    wave=json.loads((d/"audit/waves.json").read_text())
    old=json.loads((d/"features/complete.json").read_text())
    require(wave["digest"]==q["digest"]==old["digest"]==sig and new==q["pack_sha"] and
            q["groups"]==220480 and q["processed"]==1212640 and q["all_flat"]==0 and
            old["pack_sha"]==sha(d/"features/pack.npz") and old["source_sha"]==sha(d/"audit/waves.json")
            and old["code_sha"]==sha(baseline/"src/scripts/icunet_pair/features.py"),
            "Reference packs or waveform provenance changed")
    with np.load(d/"features/pack.npz",allow_pickle=False) as hist:
        for k in ("X","ids","channels","names","banks","oz"):
            require(np.array_equal(a[k],hist[k]),"Rechecked inputs differ "+k)
    require(a["occ"].shape==(1060,len(ALL),30),"Missing corrected O1/O2 reference")
    source=table.set_index("id").loc[rows.id].reset_index()
    for key in ("id","pid","session","state","fold","sha","path","diagnosis"):
        require(np.array_equal(df[key],rows[key]) and np.array_equal(df[key],source[key]),"History mismatch "+key)
    private=args.out/"private"
    loc=json.loads((args.out/"localization.json").read_text())
    require(all(sha(private/k)==v for k,v in loc.items()),"Modified localization")
    times=pd.read_csv(private/"recordings.csv").set_index("id").loc[rows.id].reset_index()
    require(np.array_equal(times.sha,rows.sha),"Source changed")
    contract=dict(sources=loc,prior_pack=old["pack_sha"],corrected_pack=new,wave=sha(d/"audit/waves.json"),
                  duration=DURATIONS,groups=group_check(),modules={Path(p).name:sha(p) for p in
                      [__file__,engine.__file__,native.__file__,steps.__file__,features.__file__,separate.__file__]})
    run=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    return rows,a,dict(sig=sig,info=info,wave=wave,run=run,times=times,contract=contract)


def init(prior,ctx):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    JOINED.update(net=separate.tensors(prior),mapping=separate.expansion(ctx["info"]["interpolation"]),
                  prior=prior,**ctx)


def exposure(original,pack,l,h):
    # Temporal propagation before a post-hoc cut, retaining channel-specific units.
    d=original[:,:,l*HZ:h*HZ].astype(float)-pack["signals"]
    return np.stack([np.sqrt(np.mean(t.reshape(5,22,-1,STEP)**2,axis=(1,3))) for t in [d]],axis=0)[0]


def describe(x,oz):
    require(x.ndim==3 and x.shape[:2]==(len(PRIMARY),22) and np.isfinite(x).all() and
            x.shape[-1]%STEP==0 and len(oz)==x.shape[-1] and np.isfinite(oz).all(),
            "Invalid feature layout")
    feat=np.stack([profile(v) for v in x])
    require(np.allclose(feat[:,5:198:9],x.astype(float).var(axis=2),rtol=2e-5,atol=1e-25),
            "Activity mismatch")
    return feat,powers(x[:,-2:])[:,:,:,2].mean(axis=1),powers(oz[None])[0,:,2]


def one(job):
    rec,folder,reference=job
    t=JOINED
    rec_id=rec["id"]
    original=t["prior"]/"outputs/waves"/(rec_id+".npz")
    require(sha(original)==t["wave"]["files"][rec_id],"Changed baseline wave")
    a,orig_flat,_=separate.load_checked(original,rec,t["sig"],t["info"])
    old=a["signals"][BIX]
    require(not orig_flat[BIX].any() and tuple(a["banks"][BIX])==PRIMARY,"Original coverage changed")
    r=native.read(rec["path"],state=rec["state"],expect=rec["sha"])
    native.source_check(r)
    source=r.signals[map_channels(r.names,CH+("Oz",))]
    # Match the archived MNE representation down to IEEE rounding.
    from scripts.icunet_pair.source import load_eeg
    mne_raw,_,_,_=load_eeg(rec)
    require(abs(mne_raw[:23]-source[:,:30000]).max()<1e-6,"MNE and digital data disagreement")
    source[:,:30000]=mne_raw[:23]
    fields,_,dc,_=steps.locked_fit(r.x)
    require(t["times"].at[rec_id,"strong"]==steps.fit_criteria(fields) and
            t["times"].at[rec_id,"lag_500"]==fields["lag_500"],"Template drift")
    if reference:
        chk=engine.pipeline(mne_raw[:23],t["net"],t["mapping"])
        require(np.array_equal(chk["signals"],old) and np.array_equal(chk["oz"],a["oz"]),
                f"Original array replay failed for {rec_id} max={abs(chk['signals']-old).max()}")
    dest=folder/(rec_id+".npz")
    receipt=folder/(rec_id+".json")
    if receipt.exists():
        prior=json.loads(receipt.read_text())
        require(prior["contract"]==t["run"] and prior["sha"]==sha(dest),"Changed intermediate")
    else:
        save={"run":t["run"],"source":r.sha,"id":rec_id}
        for tag,(l,h) in ARMS.items():
            y=steps.remove(source,fields,dc) if tag=="subtract" else source
            pack=engine.pipeline(y[:,l*250:h*250],t["net"],t["mapping"])
            for key,arr in pack.items():
                save[tag+"_"+key]=arr
        pending=dest.with_suffix(".tmp.npz")
        np.savez(pending,**save)
        pending.replace(dest)
        as_json(receipt,dict(contract=t["run"],sha=sha(dest)))
    with np.load(dest,allow_pickle=False) as z:
        require(str(z["run"])==t["run"] and str(z["source"])==r.sha and str(z["id"])==rec_id,
                "Source mismatch")
        # Always recheck serialized arrays, including resumed work.
        out={};diag=[];retry=[]
        for tag,(l,h) in DURATIONS.items():
            if tag in ARMS:
                p={k[len(tag)+1:]:z[k] for k in z.files if k.startswith(tag+"_")}
                flat,err=engine.validate(p)
                d=p["diag"]
                diag.append((tag,len(d),int((d[:,:,1]==0).sum()),int((d[:,:,1]==1).sum()),
                             len(p["retries"]),err))
                for v in p["retries"]:
                    retry.append(dict(id=rec_id,arm=tag,window=int(v[0]),channel=CH[int(v[1])],
                                      frequency=v[2],before=v[3],loading=v[4],after=v[5]))
                x,oz=p["signals"],p["oz"]
                out[tag+"_diff"]=exposure(old,p,l,h)
            else:
                x,oz=old[:,:,l*HZ:h*HZ],a["oz"][l*HZ:h*HZ]
                flat=np.ptp(x.reshape(5,22,-1,STEP),axis=3)==0
                require(not flat.any(),"Unexpected flat signal in archived window")
            require(x.shape==(5,22,(h-l)*HZ),"Bad intervention shape")
            for key,arr in zip(("X","occ","oz"),describe(x,oz)):
                out[tag+"_"+key]=arr
            out[tag+"_flat"]=flat
    return out,diag,retry,json.loads(receipt.read_text())["sha"]


def coverage(df,arm,flat):
    rows=[]
    for (state,fold),d in df.groupby(["state","fold"]):
        for i,b in enumerate(PRIMARY):
            u=~flat[d.index,i]
            blank=~u.any((1,2))
            rows.append(dict(arm=arm,state=state,fold=fold,bank=b,people=d.pid.nunique(),records=len(d),
                    actual=22,missing=0,windows=u.shape[-1]*len(d),nonflat=u.sum(),expected=u.size,
                    lowest=u.sum(1).min(),flat_records=blank.sum(),flat_people=d.pid[blank].nunique(),
                    **dict(zip(CH,u.sum((0,2))))))
    return rows


def checked(args):
    rows,a,ctx=references(args)
    base=args.out/"paired"
    receipt=json.loads((base/"sealed.json").read_text())
    require(receipt["run"]==ctx["run"] and all(sha(base/k)==v for k,v in receipt["inputs"].items()),
            "Changed intervention receipt")
    with np.load(base/"features.npz",allow_pickle=False) as data:
        require(np.array_equal(data["id"],rows.id) and tuple(data["names"])==NAMES and
                tuple(data["ch"])==CH and tuple(data["banks"])==PRIMARY,"Unexpected order")
        arrays={k:data[k] for k in data.files}
    for tag,(l,h) in DURATIONS.items():
        z=arrays[tag+"_X"]
        require(z.shape==(1060,5,333) and np.isfinite(z).all(),"Feature error "+tag)
        require(arrays[tag+"_flat"].shape==(1060,5,22,(h-l)//4),"Window coverage mismatch")
    require(np.array_equal(arrays["baseline_X"],a["X"][:,BIX]),"Reference features differ")
    return rows,arrays,receipt


def run(args):
    rows,a,ctx=references(args)
    folder=args.out/"paired"
    private=args.out/"private"/"paired_waves"/ctx["run"]
    private.mkdir(parents=True,exist_ok=True)
    folder.mkdir(exist_ok=True)
    times=ctx.pop("times")
    ctx["times"]=times.set_index("id")
    # Audit 120/121 s, both groups and states, plus all retained weak fits.
    ref=set(times.groupby(["state","diagnosis","seconds"]).head(1).id)|set(times.id[~times.strong])
    jobs=[(r,private,r["id"] in ref) for r in rows.to_dict("records") if not args.smoke or r["id"] in ref]
    start=monotonic()
    print("START",len(jobs),ctx["run"],"references",len(ref),flush=True)
    data=[];gates=[];retries=[];keys={}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(args.prior,ctx)) as pool:
        for i,(output,diags,retry,key) in enumerate(pool.map(one,jobs)):
            rec=jobs[i][0]
            ix=rows.index[rows.id==rec["id"]][0]
            require(np.array_equal(output["baseline_X"],a["X"][ix,BIX]) and
                    np.allclose(output["baseline_occ"],a["occ"][ix,BIX],rtol=1e-12,atol=1e-15) and
                    np.allclose(output["baseline_oz"],a["oz"][ix,:,2],rtol=1e-12,atol=1e-15),
                    f"Frozen feature mismatch {rec['id']}")
            keys[rec["id"]]=key
            for tag,n,p,b,k,e in diags:
                require(n*22==p+b,"Unresolved candidate")
                gates.append(dict(id=rec["id"],state=rec["state"],fold=rec["fold"],arm=tag,
                                  windows=n,groups=n*4,expected=n*4,processed=p,below=b,retries=k,error=e))
            retries.extend(retry);data.append(output)
            if i==0 or (i+1)%25==0 or i+1==len(jobs):
                print("VERIFIED",i+1,round(monotonic()-start,2),flush=True)
    if args.smoke:
        return
    pack={k:np.stack([row[k] for row in data]) for k in data[0]}
    audits=[r for tag in DURATIONS for r in coverage(rows,tag,pack[tag+"_flat"])]
    pd.DataFrame(audits).to_csv(folder/"coverage.csv",index=False)
    pd.DataFrame(gates).to_csv(folder/"gates.csv",index=False)
    pd.DataFrame(retries,columns=["id","arm","window","channel","frequency","before","loading","after"]).to_csv(
        folder/"retries.csv",index=False)
    np.savez(folder/"features.npz",id=rows.id.to_numpy(str),names=NAMES,ch=CH,banks=PRIMARY,**pack)
    as_json(folder/"waves.json",keys)
    receipt=dict(run=ctx["run"],contract=ctx["contract"],samples=len(rows),verified_reference=len(ref),
                 runtime=monotonic()-start,inputs={n:sha(folder/n) for n in
                  ["features.npz","waves.json","coverage.csv","gates.csv","retries.csv"]})
    as_json(folder/"sealed.json",receipt)
    checked(args)
    print("SEALED",len(rows),len(retries),flush=True)


if __name__=="__main__":
    p=parser()
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
