"""Locked feature extraction after the entire batch has passed input and branch checks."""
from __future__ import annotations
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch

from eeg_bg.features.connectivity import connectivity_features_for_layout
from eeg_bg.features.extraction import extract_epoch_features_for_layout
from .protocol import (ALL, BANKS, CH, HZ, NS, NAMES, PAIRS, STEP, WELCH, as_json,
                       order_check, require, sha)
from .separate import check_audit, load_checked

BANDS = {"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,40)}


def profile(x):
    p=extract_epoch_features_for_layout(x,CH,HZ,CH,PAIRS,nperseg=WELCH["nperseg"],
                                        freq_band=tuple(WELCH["freq_band"]))
    c=connectivity_features_for_layout(x,CH,HZ,CH,PAIRS,nperseg=250)
    feat=np.r_[p,c].astype(np.float32)
    require(feat.shape==(len(NAMES),) and np.isfinite(feat).all(), "Bad features")
    return feat


def powers(x):
    """Hann Welch with 30 non-overlapping 4-s periods; retain period spectra for sensitivity."""
    wt=np.hanning(STEP+1)[:-1]
    part=x.astype(float).reshape(*x.shape[:-1],-1,STEP)
    y=(part-part.mean(axis=-1,keepdims=True))*wt
    F=np.fft.rfft(y,axis=-1)
    freq=np.fft.rfftfreq(STEP,d=1/HZ)
    F*=np.sqrt(2/(HZ*(wt**2).sum()))
    out=[]
    for a,b in BANDS.values():
        loc=(freq>=a)&(freq<=b)
        p=np.trapezoid(abs(F[...,loc])**2,freq[loc],axis=-1)
        out.append(p)
    require(np.isfinite(out).all(),"Invalid band power")
    return np.stack(out,axis=-1)


def physiology(a):
    x=a["signals"]
    raw=x[0]
    keep=np.max(np.abs(raw).reshape(22,-1,STEP),axis=(0,2))<=200
    power=powers(x)
    oz=powers(a["oz"][None,:])[0]
    frontal=np.mean(power[0,:2,:,0],axis=0)
    require(CH[-2:]==("O1","O2"),"Occipital order changed")
    occ=power[:,-2:,:,2].mean(axis=1)
    require(occ.shape==(len(ALL),30),"Unexpected occipital time series dimensions")
    eog=np.full((len(ALL),2),np.nan)
    if len(a["eog"]):
        # EC only. Coupling with vertical and horizontal EOG, averaged over Fp1 & Fp2.
        for i in range(len(ALL)):
            y=x[i,:2]
            e=a["eog"]
            if (np.std(e,axis=1)>0).all() and (np.std(y,axis=1)>0).all():
                eog[i]=np.mean(abs(np.corrcoef(np.r_[y,e])[:2,2:]),axis=0)
    return {"absolute":power.mean(axis=2), "occ":occ,"keep":keep,"frontal":frontal,
            "oz":oz, "eog":eog, "sd":x.astype(float).std(axis=-1),
            "peak":np.abs(x).max((1,2)), "near_flat":(np.ptp(x.reshape(len(ALL),22,-1,STEP),axis=-1)
                                                     <1e-6).sum((1,2))}


def extract(item):
    rec,root,info,digest,expected=item
    file=root/"outputs/waves"/(rec["id"]+".npz")
    require(sha(file)==expected,"Wrong cache "+rec["id"])
    a,m,err=load_checked(file,rec,digest,info)
    order_check(a["ch"])
    x=a["signals"]
    z=physiology(a)
    z["X"]=np.stack([profile(b) for b in x])
    z["half"]=profile(x[0]*.5)
    # Validate all columns and identities independently of the model.
    require(np.allclose(z["X"][:,5:198:9],z["sd"]**2,rtol=2e-5,atol=1e-25),
            rec["id"]+": activity / channel order")
    return z


def main(args):
    df,info,digest,obj=check_audit(args.root)
    out=args.root/"outputs"
    pilot=args.smoke
    mode="pilot" if pilot else "waves"
    report=out/"audit"/(mode+".json")
    wave=json.loads(report.read_text())
    require(wave["digest"]==digest and wave["processed"]+wave["below"]==wave["candidates"] and
            wave["all_flat"]==0 and wave["max_roundtrip_error"]<1e-5, "Wave audit failed")
    require(json.loads((out/"audit/parity.json").read_text())["digest"]==digest, "Pilot not verified")
    if pilot:
        df=df[df.id.isin(wave["files"])]
    require(set(wave["files"])==set(df.id), "Incomplete branch audit")
    dest=out/("pilot_features" if pilot else "features")
    dest.mkdir(exist_ok=True)
    t=time.monotonic()
    argslist=[(r,args.root,info,digest,wave["files"][r["id"]]) for r in df.to_dict("records")]
    results=[]
    print("EXTRACT",len(df),len(ALL),len(NAMES),"workers",args.workers,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i,x in enumerate(ex.map(extract,argslist,chunksize=2),start=1):
            results.append(x)
            if i%20==0 or i==len(df):
                print(f"FEATURES {i}/{len(df)} elapsed={time.monotonic()-t:.1f}s",flush=True)
    arrays={k:np.stack([entry[k] for entry in results]) for k in results[0]}
    np.savez(dest/"pack.tmp.npz",**arrays,ids=df.id.to_numpy(str),names=NAMES,
             channels=CH,banks=ALL,bands=list(BANDS))
    (dest/"pack.tmp.npz").replace(dest/"pack.npz")
    src=Path(__file__).resolve().parents[2]/"eeg_bg/features"
    module_hashes={file.name:sha(file) for file in sorted(src.glob("*.py"))}
    bundle=dict(digest=digest,source_sha=sha(report),code_sha=sha(__file__),modules=module_hashes,
                pack_sha=sha(dest/"pack.npz"),dimensions=list(arrays["X"].shape),
                names=list(NAMES),banks=list(ALL), seconds=time.monotonic()-t,
                ok200=int(arrays["keep"].sum()), n4=int(arrays["keep"].size))
    as_json(dest/"complete.json",bundle)
    print("SEALED",bundle["dimensions"],bundle["pack_sha"],bundle["ok200"],flush=True)


def read_pack(root):
    df,info,digest,obj=check_audit(root)
    out=root/"outputs"
    f=out/"features/pack.npz"
    receipt=json.loads((f.parent/"complete.json").read_text())
    require(sha(f)==receipt["pack_sha"] and receipt["digest"]==digest and
            receipt["code_sha"]==sha(__file__) and receipt["source_sha"]==sha(out/"audit/waves.json"),
            "Mixed source or feature cache")
    src=Path(__file__).resolve().parents[2]/"eeg_bg/features"
    require(receipt["modules"]=={file.name:sha(file) for file in sorted(src.glob("*.py"))},
            "Feature extraction code changed")
    with np.load(f,allow_pickle=False) as pack:
        a={key:pack[key] for key in pack.files}
    require(tuple(a["banks"])==ALL and tuple(a["channels"])==CH
            and tuple(a["names"])==NAMES and tuple(a["bands"])==tuple(BANDS)
            and np.array_equal(a["ids"],df.id.to_numpy(str)), "Bad feature layout")
    require(a["X"].shape==(len(df),len(ALL),333) and np.isfinite(a["X"]).all()
            and np.isfinite(a["half"]).all(), "Invalid feature matrix")
    return df,a,receipt["pack_sha"]


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--workers",type=int,default=10)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    with (args.root/"outputs/features.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
