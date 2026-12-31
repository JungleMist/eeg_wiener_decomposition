"""Independent SciPy period power and cross spectra, with an exact predictor replay option."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import csd,welch

from .features import BANDS,profile,read_pack
from .protocol import ALL,BANKS,CH,HZ,STEP,as_json,order_check,require,sha
from .separate import check_audit,load_checked


def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def integrate(f,px,lo,hi):
    idx=(f>=lo)&(f<=hi)
    return np.trapezoid(px[...,idx],f[idx],axis=-1)


def reference(x,oz):
    """Period PSD for all real electrodes. Keep the two spatial axes explicit."""
    n,bands=len(ALL),len(BANDS)
    require(x.shape==(n,22,30*STEP) and oz.shape==(30*STEP,),"Bad reference input")
    data=x.astype(float).reshape(n,22,30,STEP)
    opts=dict(fs=HZ,nperseg=STEP,noverlap=0,window="hann",detrend="constant",axis=-1)
    f,psd=welch(data,**opts)
    absolute=np.stack([integrate(f,psd,lo,hi) for lo,hi in BANDS.values()],axis=-1)
    require(absolute.shape==(n,22,30,bands),"Band layout")
    alpha=absolute[...,2]
    occ=(alpha[:,CH.index("O1")]+alpha[:,CH.index("O2")])/2
    fp=(absolute[0,0,:,0]+absolute[0,1,:,0])/2
    oz_f,oz_psd=welch(oz.astype(float).reshape(30,STEP),**opts)
    oz_ref=np.stack([integrate(oz_f,oz_psd,lo,hi) for lo,hi in BANDS.values()],axis=-1)
    cross=[]
    for left,right in BANKS.values():
        i,j=ALL.index(left),ALL.index(right)
        freq,z=csd(data[i,-2:],data[j,-2:],**opts)
        term=2*integrate(freq,z.real,8,13).mean(axis=0)
        require(np.allclose(occ[i]+occ[j]+term,occ[0],rtol=3e-5,atol=2e-5),
                "Cross spectrum disagrees with reconstructed power")
        cross.append(term)
    keep=np.max(np.abs(data[0]),axis=(0,2))<=200.
    return occ,np.stack(cross),absolute.mean(axis=2),oz_ref,fp,keep


def one(item):
    rec,root,info,digest,h,replay=item
    file=root/"outputs/waves"/(rec["id"]+".npz")
    require(sha(file)==h,"Wave changed before recalculation")
    z,mask,error=load_checked(file,rec,digest,info)
    x=z["signals"]
    if replay:
        return np.stack([profile(b) for b in x]),profile(x[0]*.5)
    return reference(x,z["oz"])


def run(args):
    t=time.monotonic()
    df,info,digest,obj=check_audit(args.root)
    frames,a,h=read_pack(args.root)
    d=args.root/"outputs"
    quality=json.loads((d/"quality/quality.json").read_text())
    w=json.loads((d/"audit/waves.json").read_text())
    require(quality["pack_sha"]==h and quality["digest"]==w["digest"]==digest and
            np.array_equal(df.id,frames.id),"Unverified pack")
    label="replay" if args.replay else "periods"
    tasks=[(r,args.root,info,digest,w["files"][r["id"]],args.replay) for r in df.to_dict("records")]
    print("START",label,len(tasks),args.workers,flush=True)
    out=d/"physiology"
    out.mkdir(exist_ok=True)
    occ,cross=[],[]
    errors={k:0. for k in ("absolute","oz","frontal")}
    keys=("X","half")
    hashes={k:fingerprint(a[k]) for k in keys}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i,row in enumerate(ex.map(one,tasks,chunksize=2)):
            if args.replay:
                for k,v in zip(keys,row):
                    require(np.array_equal(v,a[k][i]) and fingerprint(v)==fingerprint(a[k][i]),
                            f"Predictor replay mismatch {k} row {i}")
            else:
                power,term,wide,oz,fp,keep=row
                require(np.array_equal(keep,a["keep"][i]),"Mask changed")
                for key,test in (("absolute",wide),("oz",oz),("frontal",fp)):
                    original=a[key][i]
                    require(np.allclose(test,original,rtol=1e-9,atol=1e-10),f"PSD drift {i}: {key}")
                    errors[key]=float(max(errors[key],np.max(abs(test-original))))
                occ.append(power)
                cross.append(term)
            if (i+1)%50==0 or i+1==len(tasks) or i==0:
                print(f"{label} {i+1}/{len(tasks)} {time.monotonic()-t:.1f}s",flush=True)
    receipt=dict(pack=h,wave=digest,code=sha(__file__),rows=len(df),predictors=hashes,
                 seconds=time.monotonic()-t)
    if not args.replay:
        occ=np.stack(occ)
        cross=np.stack(cross)
        require(occ.shape==(len(df),13,30) and np.allclose(occ.mean(-1),
                a["absolute"][:,:,-2:,2].mean(-1),rtol=1e-9,atol=1e-10),"Bad reference")
        if a["occ"].shape==occ.shape:
            require(np.allclose(a["occ"],occ,rtol=1e-9,atol=1e-10),"Wrong period values")
        else:
            require(h=="d815fca69e89eeb3db9303bb0b789bf8c4dad4cb40575dd5f435a1675aec8842"
                    and a["occ"].shape==(len(df),2,30),"Unexpected legacy field")
        np.savez(out/"periods.tmp.npz",occ=occ,cross=cross,channels=CH,banks=ALL,
                 ids=df.id.to_numpy(str),methods=list(BANKS))
        (out/"periods.tmp.npz").replace(out/"periods.npz")
        receipt.update(old_shape=list(a["occ"].shape),shape=list(occ.shape),
                       errors=errors,sha=sha(out/"periods.npz"))
    as_json(out/(label+".json"),receipt)
    print("SEALED",label,receipt,flush=True)


def read_corrected(root):
    df,a,h=read_pack(root)
    folder=root/"outputs/physiology"
    rec=json.loads((folder/"periods.json").read_text())
    require(rec["pack"]==h and rec["code"]==sha(__file__) and
            rec["sha"]==sha(folder/"periods.npz") and rec["rows"]==len(df),
            "Independent physiology receipt mismatch")
    with np.load(folder/"periods.npz",allow_pickle=False) as z:
        order_check(z["channels"])
        require(tuple(z["banks"])==ALL and tuple(z["methods"])==tuple(BANKS)
                and np.array_equal(z["ids"],df.id.to_numpy(str)),"Bad period indices")
        a["occ"]=z["occ"]
        a["cross"]=z["cross"]
    require(a["occ"].shape==(len(df),13,30) and a["cross"].shape==(len(df),6,30) and
            all(fingerprint(a[k])==v for k,v in rec["predictors"].items()),"Changed predictors")
    return df,a,h


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    name="replay" if args.replay else "periods"
    with (args.root/"outputs"/(name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
