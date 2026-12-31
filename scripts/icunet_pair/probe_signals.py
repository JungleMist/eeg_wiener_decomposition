"""Exploratory paired perturbations on first available EO visits. No labels enter the signals."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor,as_completed

import numpy as np
import pandas as pd

from . import separate as sep
from .design import PRIMARY
from .phases import batched
from .protocol import (ALL, CH, HZ, NS, PHASES, GROUPS, require,sha,as_json,diagnostic_check,
                       group_check,order_check,wave_check)
from .source import load_eeg
from .quality import check_quality

PROBES=("posterior10","posterior6","focal10","frontal_pulse")
POLARITIES=(1,-1)
BIX=[ALL.index(b) for b in PRIMARY]
STORE={}


def increment(kind,number):
    """Synthetic sensor patterns, not biophysical source-localization models."""
    require(kind in PROBES,"Invalid probe")
    rng=np.random.default_rng(20731027+int(number))
    t=np.arange(30000,dtype=float)/250
    phase,start=rng.uniform(0,2*np.pi,2)
    if kind=="frontal_pulse":
        w=dict(Fp1=1.,Fp2=1.,F3=.45,F4=.45,Fz=.40,F7=.25,F8=.25)
        centers=np.arange(3,120,6)+rng.uniform(-.5,.5,20)
        z=np.zeros_like(t)
        for c in centers:
            z+=75*np.exp(-.5*((t-c)/.065)**2)
    else:
        w=(dict(O1=1.) if kind=="focal10" else dict(O1=1.,O2=1.,P3=.55,P4=.55,Pz=.7))
        f=6. if kind=="posterior6" else 10.
        amp=1+.45*np.sin(2*np.pi*.2*t+start)
        z=amp*np.sin(2*np.pi*f*t+phase)
        z*=5/np.sqrt(np.mean(z*z))
    return np.array([w.get(ch,0.) for ch in CH])[:,None]*z


def probe_digest(base):
    return hashlib.sha256((base+sha(__file__)).encode()).hexdigest()


def input_refs(root):
    df,info,digest,_=sep.check_audit(root)
    study=df[(df.fold==0)&df.state.eq("eo")].drop_duplicates("pid").copy()
    require(len(study)==98 and study.pid.is_unique,"Unmatched EO subjects")
    old=json.loads((root/"outputs/audit/waves.json").read_text())
    require(old["digest"]==digest and old["all_flat"]==0,"Missing base inputs")
    recs=[]
    for number,rec in enumerate(study.to_dict("records")):
        rec.update(number=number,baseline_hash=old["files"][rec["id"]])
        recs.append(rec)
    return recs,info,digest,probe_digest(digest)


def read_baseline(root,rec,info,digest):
    dest=root/"outputs/waves"/(rec["id"]+".npz")
    require(sha(dest)==rec["baseline_hash"],"Baseline changed")
    ref,_,_=sep.load_checked(dest,rec,digest,info)
    return ref["signals"][BIX]


def initialize(root,info,digest,stamp):
    sep.initialize(root,info,digest,False)
    STORE.update(root=root,info=info,digest=digest,stamp=stamp)


def split(x):
    order_check(CH)
    group_check()
    require(x.shape==(22,30000) and np.isfinite(x).all() and
            np.all(np.ptp(x.reshape(22,30,-1),axis=2)>0),"Perturbed input rejected")
    pre=sep.before(x)
    raw=sep.after(pre)
    wave_check(raw,"raw")
    mat,zero,idx=sep.mapping
    projected=mat@pre
    require(np.array_equal(projected[idx],pre),"Wrong perturbed projection")
    u=sep.after(sep.ic_forward(projected,sep.net)[idx])
    waves,stats,retries=batched(raw)
    d=diagnostic_check(stats["g01"])
    s=waves["g01"]
    windows=stats["g01"]["window_diagnostics"]
    rms=np.asarray([w["group_max_bin_rms_uv"] for w in windows])
    opened=np.asarray([w["group_coherent_gate_open"] for w in windows])
    return np.stack([raw,u,raw-u,s,raw-s]),d,retries[retries[:,0]==PHASES["g01"]],rms,opened


def validate(x,d,retry,rms,opened):
    require(x.shape==(len(PRIMARY),22,NS) and np.isfinite(x).all(),"Bad probe shape")
    require(d.shape==(13,5,22) and np.max(d[:,3])<=50,"Bad probe diagnostics")
    require(rms.shape==(13,4) and np.isfinite(rms).all() and opened.shape==rms.shape
            and opened.all(),"Invalid gate values")
    require(retry.ndim==2 and retry.shape[1]==7 and np.isfinite(retry).all()
            and np.all(retry[:,4]>50) and np.all(retry[:,6]<=50),"Bad probe repair")
    g=group_check()
    groups=list(g["groups"])
    keys=[k+"::"+ch for k,group in zip(groups,GROUPS) for ch in group]
    windows=[]
    for j,(st,frac,coh,h,weight) in enumerate(d):
        windows.append(dict(window_index=j,start_sample=(j-1)*1250,candidate_keys=keys,
           group_gate_keys=groups,candidate_status=st.tolist(),phase_gate_pass_fraction=frac,
           candidate_coherence=coh,candidate_max_abs_h=h,candidate_fusion_weight=weight,
           group_max_bin_rms_uv=rms[j],group_coherent_gate_open=opened[j]))
    diag={"window_diagnostics":windows}
    diagnostic_check(diag)
    types=np.stack([wave_check(z,k,diag=diag if k=="g01_c" else None) for z,k in zip(x,PRIMARY)])
    errors=[np.linalg.norm(x[0].astype(float)-x[i]-x[i+1])/np.linalg.norm(x[0].astype(float))
            for i in (1,3)]
    require(max(errors)<2e-5,"Perturbed branches not additive")
    return types,max(errors)


def read_probe(file,rec,kind,sign,stamp):
    with np.load(file,allow_pickle=False) as z:
        order_check(z["ch"])
        require(tuple(z["banks"])==PRIMARY and z["stamp"].item()==stamp and
                z["id"].item()==rec["id"] and z["sha"].item()==rec["sha"] and
                z["kind"].item()==kind and z["sign"].item()==sign,"Probe identity mismatch")
        x,d,retry,rms,opened=z["x"],z["d"],z["retry"],z["rms"],z["opened"]
    types,err=validate(x,d,retry,rms,opened)
    return x,types,d[:,0].astype(np.uint8),retry,err


def filename(rec,kind,sign):
    return f'{rec["number"]:03d}_{kind}_{"plus" if sign==1 else "minus"}.npz'


def one_subject(rec):
    root,stamp=STORE["root"],STORE["stamp"]
    ref=read_baseline(root,rec,STORE["info"],STORE["digest"])
    signals,names,idx,_=load_eeg(rec)
    order_check([names[i].lower() for i in idx[:22]],[ch.lower() for ch in CH])
    signals=signals[:22]
    require(np.array_equal(sep.after(sep.before(signals)),ref[0]),"Unperturbed input drift")
    dest=root/"outputs/probes/waves"
    outputs=[]
    for kind in PROBES:
        q=increment(kind,rec["number"])
        linear=sep.after(sep.before(q)).astype(float)
        for sign in POLARITIES:
            file=dest/filename(rec,kind,sign)
            if not file.is_file():
                x,d,retry,rms,opened=split(signals+sign*q)
                validate(x,d,retry,rms,opened)
                tmp=file.with_suffix(".partial.npz")
                np.savez(tmp,x=x,d=d,retry=retry,rms=rms,opened=opened,id=rec["id"],sha=rec["sha"],stamp=stamp,
                         kind=kind,sign=sign,ch=CH,banks=PRIMARY)
                tmp.replace(file)
            x,typ,st,retry,err=read_probe(file,rec,kind,sign,stamp)
            deviation=np.linalg.norm(x[0].astype(float)-ref[0]-sign*linear)/np.linalg.norm(linear)
            require(deviation<2e-5,"Distorted reference increment")
            outputs.append((file.name,sha(file),typ,st,retry,err,deviation))
    return rec["number"],outputs


def run(args):
    check_quality(args.root,False)
    recs,info,digest,stamp=input_refs(args.root)
    dest=args.root/"outputs/probes"
    (dest/"waves").mkdir(exist_ok=True,parents=True)
    if args.smoke:
        recs=recs[:2]
    t=time.monotonic()
    table={}
    print("START probes EO",len(recs),"subjects",args.workers,"workers",stamp,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,
                             initargs=(args.root,info,digest,stamp)) as pool:
        futs=[pool.submit(one_subject,r) for r in recs]
        for f in as_completed(futs):
            k,results=f.result()
            table[k]=results
            if len(table)%5==0 or len(table)<=2 or len(table)==len(recs):
                print(f"PROBED {len(table)}/{len(recs)} {time.monotonic()-t:.1f}s",flush=True)
    rows=[a for i in range(len(recs)) for a in table[i]]
    names=[a[0] for a in rows]
    require(len(names)==len(set(names))==8*len(recs),"Partial probes")
    types=np.stack([v[2] for v in rows])
    status=np.stack([v[3] for v in rows])
    logs=[(v[0],*r.tolist()) for v in rows for r in v[4]]
    name="pilot" if args.smoke else "waves"
    np.savez_compressed(dest/(name+"_coverage.npz"),files=names,types=types,status=status,
                        banks=PRIMARY,ch=CH)
    pd.DataFrame(logs,columns=["file","phase","window","channel_index","hz","initial_peak",
                               "reg","final_peak"]).to_csv(dest/(name+"_retries.csv"),index=False)
    report=dict(digest=stamp,base=digest,files={a[0]:a[1] for a in rows},count=len(rows),
        seconds=time.monotonic()-t,subjects=len(recs),all_chwindows=types.size,flat=int((types>0).sum()),
        constant=int((types==2).sum()),min_nonflat=int((types==0).sum(2).min()),
        targets=status.size,processed=int((status==0).sum()),below=int((status==1).sum()),
        groups=len(rows)*13*4,adjustments=len(logs),max_error=float(max(v[5] for v in rows)),
        max_input_error=float(max(v[6] for v in rows)),coverage=sha(dest/(name+"_coverage.npz")),
        numeric=sha(dest/(name+"_retries.csv")))
    as_json(dest/(name+".json"),report)
    print("SEALED probes",{k:v for k,v in report.items() if k!="files"},flush=True)


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--workers",type=int,default=6)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    with (args.root/"outputs/probes.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
