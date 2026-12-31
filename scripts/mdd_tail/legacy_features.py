"""Historical 12 s window analysis, excluding unresolved archived branches from fitting.

All new feature banks are rebuilt from source. Paired phases are validated
before resampling and immediately before conversion to predictors. Stored
diagnostics and the historical EDFs are used for a numerical audit only.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import monotonic
import numpy as np
import pandas as pd
from scipy.signal import resample_poly,welch
from scripts.icunet_pair import features,phases
from scripts.icunet_pair.protocol import CH,NAMES,group_check,require,order_check,as_json,sha
from scripts.icunet_pair.source import ensure_cpu
from . import legacy_wave,legacyproof,archive,steps,native
from .inventory import checked_files,parser
from .legacy_wave import PHASES,ARMS,BANKS,FS,generate,assess
from .legacyproof import source,confirm
from .steps import remove,locked_fit,fit_criteria
from .native import waveform

BANDS={"delta":(.5,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,40)}


def spectral(inp):
    f,p=welch(inp.astype(float),fs=125,nperseg=500,window="boxcar",axis=-1)
    b=[]
    for lo,hi in BANDS.values():
        mask=(f>=lo)&(f<=hi)
        b.append(np.trapezoid(p[...,mask],f[mask],axis=-1))
    pwr=np.stack(b,-1)
    a,c=pwr[1::2],pwr[2::2]
    share=c/(a+c+1e-30)
    require(share.shape==(4,22,5) and np.isfinite(share).all(),"Band mapping failure")
    return share,pwr


def read_rows(args):
    ensure_cpu()
    df,_=checked_files(args)
    df=df.sort_values(["state","pid","session"]).reset_index(drop=True)
    src=json.loads((args.out/"localization.json").read_text())
    require(sha(args.out/"private/recordings.csv")==src["recordings.csv"],"Changed clocks")
    t=pd.read_csv(args.out/"private/recordings.csv").set_index("id").loc[df.id]
    require(np.array_equal(t.sha,df.sha) and df.groupby("pid").fold.nunique().eq(1).all(),
            "Mismatched input folds")
    df["strong"]=t.strong.to_numpy()
    df["lag_500"]=t.lag_500.to_numpy()
    modules=[__file__,archive.__file__,legacyproof.__file__,legacy_wave.__file__,steps.__file__,
             native.__file__,features.__file__,phases.__file__]
    base=Path(__file__).resolve().parents[2]
    modules+=sorted((base/"eeg_bg/decomposition").glob("*.py"))+sorted((base/"eeg_bg/features").glob("*.py"))
    contract=dict(inputs=src,groups=group_check(),phases=PHASES,arms=ARMS,code={
                      str(Path(p).resolve().relative_to(base)):sha(p) for p in modules})
    checksum=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    return df,contract,checksum


def extract(row):
    r,x=source(row)
    f,_,template,_=locked_fit(r.x)
    require(f["lag_500"]==row["lag_500"] and fit_criteria(f)==row["strong"],"Clock misalignment")
    extended=r.x*1e-6
    extended[:,:30000]=x
    x1=remove(extended,f,template)[:,:30000]
    waveform(x1,FS,CH)
    out={};retry_rows=[]
    for key,base,y,diag,retries,prior in generate(x,x1):
        if key=="full":
            report,issues=confirm(row,base,diag,prior)
            require(all(e["reason"] in ("gated","numerical","quantized") for e in issues),
                    f"Unexplained historical zero: {row['id']}")
            out["verification"]=np.array([[q["original_s_lsb_error"],q["original_c_lsb_error"],
                                           q["max_h_error"],q["score_error"]] for q in report])
            out["sources"]=np.array([[q["meta_sha"],q["spec_sha"],q["coh_sha"]] for q in report])
            out["flat_reasons"]=np.array([sum(i["reason"]==k for i in issues)
                                          for k in ("gated","numerical","quantized")])
        v,native_flat=assess(base,y,diag,retries,FS)
        # Match the original 250 -> 125 Hz operator and post-filter float32 cache.
        model=resample_poly(v*1e6,1,2,axis=-1).astype(np.float32)
        flat=np.ptp(model.reshape(9,22,-1,500),axis=3)==0
        require(np.isfinite(model).all() and np.isfinite(v).all() and
                not (flat&~native_flat).any() and (~flat).any((1,2)).all(),"Resampling degeneration")
        require((np.ptp(model[0].reshape(22,-1,500),axis=2)>0).all(),"Flat raw model channel")
        for j in range(4):
            error=np.linalg.norm(model[1+j*2].astype(float)+model[2+j*2]-model[0])/np.linalg.norm(model[0])
            require(error<1.e-5,"Unbounded component error")
        X=np.stack([features.profile(s) for s in model])
        require(np.allclose(X[:,5:198:9],model.astype(float).var(axis=-1),rtol=2e-5,atol=1e-25),
                "Hjorth column/variance mismatch")
        share,pwr=spectral(model)
        out.update({key+"_"+k:i for k,i in dict(X=X,share=share,power=pwr,flat=flat,orig=native_flat,
            diag=diag,peak=abs(model).reshape(9,22,-1,500).max(axis=(1,3))).items()})
        for w,j,c,hz,u,t,z in retries:
            retry_rows.append((key,w,PHASES[j],CH[c],hz,u,t,z))
    return out,np.array(retry_rows,dtype=str).reshape(-1,8)


def work(job):
    row,path,sig=job
    cache=path/(row["id"]+".npz")
    note=path/(row["id"]+".json")
    if not note.exists():
        pack,retries=extract(row)
        tmp=cache.with_suffix(".new.npz")
        np.savez_compressed(tmp,**pack,retries=retries,id=row["id"],input_sha=row["sha"],sig=sig,
                            channels=CH,banks=BANKS,names=NAMES)
        tmp.replace(cache)
        as_json(note,dict(sha=sha(cache),sig=sig))
    receipt=json.loads(note.read_text())
    require(receipt["sig"]==sig and receipt["sha"]==sha(cache),"Changed feature cache")
    with np.load(cache,allow_pickle=False) as f:
        require(str(f["sig"])==sig and str(f["id"])==row["id"] and str(f["input_sha"])==row["sha"],
                "Changed source")
        order_check(f["channels"]); order_check(f["banks"],BANKS);order_check(f["names"],NAMES)
        pack={name:f[name] for name in f.files if name not in ("retries","id","input_sha","sig",
                                                               "channels","banks","names")}
        retries=f["retries"]
    for key,(l,h) in ARMS.items():
        diag=pack[key+"_diag"]
        require(diag.shape==(4,5,(h-l)//12,22) and np.isfinite(diag).all(),"Malformed diagnostics")
        issues=set(tuple(map(int,v)) for v in np.argwhere(diag[:,0]==2))
        changes={(PHASES.index(p),int(w),CH.index(c)) for tag,w,p,c,*_ in retries if tag==key}
        require(issues==changes and np.isin(diag[:,0],[0,1,2]).all() and all(
            float(e)>50 and float(t)>1e-4 and float(z)<=50 for *_,e,t,z in retries),"Unresolved retries")
        require(pack[key+"_X"].shape==(9,333) and np.isfinite(pack[key+"_X"]).all() and
                pack[key+"_flat"].shape==(9,22,(h-l)//4) and
                (~pack[key+"_flat"]).any((1,2)).all(),"Bad feature or coverage shape")
    return pack,retries,receipt["sha"]


def coverage(df,v):
    summaries=[]
    for (state,fold),sub in df.groupby(["state","fold"]):
        for key in ARMS:
            for level in ("orig","flat"):
                masks=v[key+"_"+level][sub.index]
                for b,k in enumerate(BANKS):
                    active=~masks[:,b]
                    blank=~active.any((1,2))
                    summaries.append(dict(state=state,fold=fold,arm=key,bank=k,level=level,
                        n=len(sub),people=sub.pid.nunique(),present=22,absent=0,
                        valid=active.sum(),total=active.size,min_nonflat=active.sum(1).min(),
                        blank=blank.sum(),blank_people=sub.pid[blank].nunique(),
                        **dict(zip(CH,active.sum((0,2))))))
    return pd.DataFrame(summaries)


def checked(args):
    df,contract,sig=read_rows(args)
    folder=args.out/"legacy"
    q=json.loads((folder/"sealed.json").read_text())
    require(sig==q["sig"] and all(v==sha(folder/k) for k,v in q["files"].items()),"Unsealed legacy features")
    with np.load(folder/"features.npz",allow_pickle=False) as z:
        order_check(z["channels"]);order_check(z["banks"],BANKS);order_check(z["names"],NAMES)
        require(np.array_equal(z["ids"],df.id) and tuple(z["bands"])==tuple(BANDS),"Wrong rows/bands")
        pack={k:z[k] for k in z.files}
    require(pack["verification"][:,:,:2].max()<=.501 and q["unresolved"]==0,"Unsupported archive")
    pd.testing.assert_frame_equal(coverage(df,pack),pd.read_csv(folder/"coverage.csv"),
                                  check_dtype=False,check_exact=True)
    return df,pack,q


def run(args):
    df,contract,sig=read_rows(args)
    folder=args.out/"legacy";private=args.out/"private"/"legacy"/sig
    folder.mkdir(exist_ok=True);private.mkdir(parents=True,exist_ok=True)
    use=df if not args.smoke else pd.concat([df.groupby(["state","diagnosis"]).head(1),
                             df[~df.strong]]).drop_duplicates("id")
    print("START",sig,len(use))
    items=[(r,private,sig) for r in use.to_dict("records")]
    start=monotonic()
    result=[];retries=[];hashes={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(q,r,h) in enumerate(pool.map(work,items,chunksize=1)):
            id_=items[i][0]["id"]
            hashes[id_]=h;result.append(q)
            retries.extend([(id_,*v) for v in r])
            if i==0 or (i+1)%25==0 or i+1==len(items):
                print("VERIFIED",i+1,len(retries),round(monotonic()-start,2),flush=True)
    if args.smoke:
        return
    v={k:np.stack([z[k] for z in result]) for k in result[0]}
    require(len(v["verification"])==1064,"Missing legacy samples")
    np.savez(folder/"features.npz",**v,bands=list(BANDS),channels=CH,banks=BANKS,names=NAMES,
             ids=df.id.to_numpy(str))
    coverage(df,v).to_csv(folder/"coverage.csv",index=False)
    pd.DataFrame(retries,columns=("id","arm","epoch","phase","channel","freq","before","loading","after")).to_csv(
        folder/"retries.csv",index=False)
    as_json(folder/"features.json",hashes)
    q=dict(sig=sig,contract=contract,elapsed=monotonic()-start,rows=len(df),unresolved=0,
           files={f:sha(folder/f) for f in ("features.npz","coverage.csv","retries.csv","features.json")})
    as_json(folder/"sealed.json",q)
    checked(args)
    print("SEALED",len(df),len(retries))


if __name__=="__main__":
    p=parser();p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
