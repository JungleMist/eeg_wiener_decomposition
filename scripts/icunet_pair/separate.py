"""Generate auditable CPU waveforms from verified source EEG. No estimators fit here."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve, firwin, resample_poly

from eeg_bg.preprocessing.continuous import wiener_continuous_raw

from .protocol import (
    ALL, BANKS, CH, ECMAD, GROUPS, HZ, NS, PHASES, PINS, TEMPLATE, NAMES,
    as_json, diagnostic_check, group_check, map_channels, order_check, require, sha, wave_check,
)
from .source import ensure_cpu, load_eeg, positions

WEIGHT_EPOCH = 60


def tensors(root):
    """Allow just the original archive's NumPy history arrays, after verifying both pins."""
    import torch
    for path in ("weights/cumbersome_model2.py","weights/checkpoint.pth.tar"):
        require(sha(root/path)==PINS[path], f"Untrusted checkpoint or source {path}")
    spec=importlib.util.spec_from_file_location("official_icu",root/"weights/cumbersome_model2.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path=root/"weights/checkpoint.pth.tar"
    unsafe=set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    require(unsafe=={"numpy.dtype","numpy.ndarray","numpy.core.multiarray._reconstruct"},
            f"Unexpected checkpoint globals {unsafe}")
    allow=[(np._core.multiarray._reconstruct,"numpy.core.multiarray._reconstruct"), np.ndarray,
           np.dtype,np.dtypes.Float64DType,np.dtypes.Float32DType,np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allow):
        ck=torch.load(path,map_location="cpu",weights_only=True)
    require(ck["epoch"]==WEIGHT_EPOCH, "Checkpoint epoch mismatch")
    model=module.UNet1(30,30)
    model.load_state_dict(ck["state_dict"],strict=True)
    model.requires_grad_(False).eval()
    require(all(p.device.type=="cpu" and not p.requires_grad for p in model.parameters()),"Wrong device")
    return model


def expansion(mapping):
    mat=np.zeros((len(TEMPLATE),len(CH)))
    require(set(mapping)==set(TEMPLATE)-set(CH),"Template complement mismatch")
    for i,c in enumerate(TEMPLATE):
        src=[c] if c in CH else mapping[c]
        require(c in CH or len(src)==len(set(src))==4, f"Invalid interpolation for {c}")
        for name in src:
            mat[i,CH.index(name)]=1/len(src)
    rows=map_channels(TEMPLATE)
    require(np.array_equal(mat[rows],np.eye(len(CH))),"Unfaithful 22-to-30 projection")
    zero=np.zeros_like(mat)
    zero[rows]=np.eye(len(CH))
    return mat,zero,rows


def fir_centered(x, coeff):
    pad=(len(coeff)-1)//2
    require(len(coeff)%2==1,"FIR length must be odd")
    return fftconvolve(np.pad(x,((0,0),(pad,pad)),mode="reflect"),coeff[None,:],
                       mode="valid",axes=-1)


def before(x):
    y=resample_poly(x,128,125,axis=-1,padtype="line")
    return fir_centered(y,firwin(1001,[1,50],pass_zero=False,fs=256))


def after(y):
    z=fir_centered(y,firwin(257,40,fs=256))
    return resample_poly(z,125,256,axis=-1,padtype="line").astype(np.float32)


def ic_forward(x, model, batch=16):
    """Global scaling per 30x1024 block, 50% overlap-add. None is the identity control."""
    import torch
    pad=512
    xp=np.pad(x,((0,0),(pad,pad)),mode="reflect")
    windows=np.lib.stride_tricks.sliding_window_view(xp,1024,axis=-1)[:,::pad,:].transpose(1,0,2)
    mu=windows.mean(axis=(1,2),keepdims=True)
    sd=windows.std(axis=(1,2),keepdims=True)
    require(np.isfinite(sd).all() and np.min(sd)>0,"Degenerate IC-U-Net block")
    z=np.ascontiguousarray((windows-mu)/sd,dtype="float32")
    if model is not None:
        with torch.inference_mode():
            z=np.concatenate([model(torch.from_numpy(z[i:i+batch])).numpy()
                              for i in range(0,len(z),batch)])
    require(z.shape==windows.shape and np.isfinite(z).all(),"Bad IC-U-Net output")
    out=np.zeros_like(xp,dtype=np.float64)
    total=np.zeros(xp.shape[-1])
    win=np.hanning(1026)[1:-1]
    for i,block in enumerate(z*sd+mu):
        sl=slice(i*pad,i*pad+1024)
        total[sl]+=win
        out[:,sl]+=block*win
    require(np.all(total[pad:-pad]>.99),"Boundary or duration error")
    return out[:,pad:-pad]/total[None,pad:-pad]


def check_audit(root, reference=False):
    ensure_cpu()
    d=root/"outputs/audit"
    info=json.loads((d/"manifest.json").read_text())
    for k,h in PINS.items():
        require(sha(root/k)==h, f"Changed {k}")
    for name in ("source","pairs"):
        require(sha(d/(name+".csv"))==info[name+"_sha"],"Source audit changed")
    require(info["groups"]==group_check() and info["ecmad"]==ECMAD and info["phases"]==PHASES,
            "Unexpected group or phase drift")
    require(info["interpolation"]==positions() and info["pins"]==PINS, "Mapping or input drift")
    order_check(info["channels"])
    require(tuple(info["features"])==NAMES and info["raw_flat"]==0, "Feature or flat source failed")
    pairs=pd.read_csv(d/"pairs.csv")
    require(len(pairs)==1060 and pairs.id.is_unique and pairs.pid.nunique()==489,"Bad source manifest")
    src=Path(__file__).resolve().parents[2]
    files=[Path(__file__),Path(__file__).with_name("protocol.py"),Path(__file__).with_name("source.py"),
           Path(__file__).with_name("phases.py"),
           src/"eeg_bg/preprocessing/continuous.py",
           *sorted((src/"eeg_bg/decomposition").glob("*.py"))]
    current={str(f.relative_to(src)):sha(f) for f in files}
    obj={"modules":current,"source_audit":sha(d/"manifest.json"),"reference":reference}
    digest=hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
    return pairs,info,digest,obj


def validated(array, rec, digest, info):
    """Reread serialized waveforms and all contributing windows on every downstream use."""
    require(array["digest"].item()==digest and array["id"].item()==rec["id"]
            and array["sha"].item()==rec["sha"],"Mixed cache/input")
    order_check(array["ch"])
    require(tuple(array["banks"])==ALL,"Bank order mismatch")
    require(array["signals"].shape==(len(ALL),len(CH),NS), "Bad waveform layout")
    require(np.array_equal(array["present"], np.ones(22,bool)), "Unexpected missing mask")
    require(np.isfinite(array["oz"]).all() and np.ptp(array["oz"])>0,"Bad Oz")
    require(array["eog"].shape==((2,NS) if rec["state"]=="ec" else (0,NS)) and
            np.isfinite(array["eog"]).all(), "Incorrect EOG coverage")
    require(info["groups"]==group_check(), "Config coverage mismatch")
    require(array["diag"].shape==(4,13,5,22), "Incomplete gate diagnostics")
    retries=array["retries"]
    cap=ECMAD["wiener"]["filter_magnitude_threshold"]
    require(retries.ndim==2 and retries.shape[1]==7 and np.isfinite(retries).all()
            and np.all(retries[:,4]>cap) and np.all(retries[:,5]>1e-4)
            and np.all(retries[:,6]<=cap) and np.max(array["diag"][:,:,3,:])<=cap,
            "Unresolved numerical exception")
    require(array["rms"].shape==(4,13,4) and np.isfinite(array["rms"]).all(), "Incomplete group RMS")
    waves=dict(zip(ALL,array["signals"],strict=True))
    stats={}
    for i,key in enumerate(PHASES):
        groups=list(info["groups"]["groups"])
        keys=[k+"::"+ch for k,g in zip(groups,GROUPS) for ch in g]
        ds=[]
        for j,(st,frac,coh,h,weight) in enumerate(array["diag"][i]):
            ds.append({"window_index":j,"start_sample":(j-1)*1250,"candidate_keys":keys,
                       "group_gate_keys":groups,"candidate_status":st.tolist(),
                       "phase_gate_pass_fraction":frac,"candidate_coherence":coh,
                       "candidate_max_abs_h":h,"candidate_fusion_weight":weight,
                       "group_max_bin_rms_uv":array["rms"][i,j],"group_coherent_gate_open":[True]*4})
        dd={"window_diagnostics":ds}
        diagnostic_check(dd)
        stats[key+"_c"]=dd
    masks=np.stack([wave_check(waves[b],b,diag=stats.get(b)) for b in ALL])
    err=[]
    for a,b in BANKS.values():
        delta=np.linalg.norm(waves[a].astype(float)+waves[b]-waves["raw"])
        relative=float(delta/np.linalg.norm(waves["raw"]))
        require(relative<2e-5,f"Reconstruction failure {a} {b} {relative}")
        err.append(relative)
    return masks,err


def load_checked(path, rec, digest, info):
    with np.load(path,allow_pickle=False) as f:
        a={name:f[name] for name in f.files}
    masks,err=validated(a,rec,digest,info)
    return a,masks,err


def initialize(root,info,digest,use_reference):
    global net, mapping, base, audit, run_hash, reference_mode
    reference_mode=use_reference
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net=tensors(root)
    mapping=expansion(info["interpolation"])
    base=root/"outputs/waves"
    audit=info
    run_hash=digest


def separate(rec):
    import mne
    x,src,idx,n=load_eeg(rec)
    order_check([src[i].lower() for i in idx[:22]],[s.lower() for s in CH])
    require(np.all(np.ptp(x[:22].reshape(22,30,-1),axis=-1)>0),"New source flat")
    group_check()
    pre=before(x)
    filtered=after(pre)
    raw=filtered[:22]
    wave_check(raw,"raw")
    waves={"raw":raw}
    eog=np.empty((0,NS),np.float32)
    if rec["state"]=="ec":
        eog=np.stack((filtered[26]-filtered[27],filtered[28]-filtered[29]))
    identity=None
    for name,matrix in zip(("ic","zero"),mapping[:2]):
        padded=matrix@pre[:22]
        require(np.array_equal(padded[mapping[2]],pre[:22]),"Template changed a real sensor")
        if identity is None:
            identity=float(np.linalg.norm(after(ic_forward(padded,None)[mapping[2]])-raw)
                           /np.linalg.norm(raw))
            require(identity<1e-5,"Round-trip scale/delay failure")
        u=after(ic_forward(padded,net)[mapping[2]])
        a,b=BANKS[name]
        waves[a]=u
        waves[b]=raw-u
        wave_check(u,a)
        wave_check(waves[b],b)
    original=mne.io.RawArray(raw.astype(float)*1e-6,mne.create_info(list(CH),HZ,"eeg"),
                             verbose="ERROR")
    diagnostics=[]
    rms=[]
    retries=np.empty((0,7))
    if not reference_mode:
        from .phases import batched
        fast,ds,retries=batched(raw)
    for tag,threshold in PHASES.items():
        cfg=deepcopy(ECMAD)
        cfg["wiener"]["phase_gate_threshold_rad"]=threshold
        problem=f"{rec['id']} phase={tag}"
        if reference_mode:
            result,diag=wiener_continuous_raw(original,cfg,subject_id=problem)
            order_check(result.ch_names)
            require(not diag["solve_failures"] and not diag["coherent_gate_closed_group_windows"],
                    problem+" numerical or unexpected gate failure")
            specific=(result.get_data()*1e6).astype(np.float32)
        else:
            specific,diag=fast[tag],ds[tag]
        try:
            diagnostics.append(diagnostic_check(diag))
        except ValueError as exc:
            raise ValueError(f"{problem} {exc}") from exc
        rms.append([w["group_max_bin_rms_uv"] for w in diag["window_diagnostics"]])
        a,b=BANKS[tag]
        waves[a]=specific
        waves[b]=raw-waves[a]
        wave_check(waves[a],a)
        wave_check(waves[b],b,diag=diag)
    return dict(signals=np.stack([waves[k] for k in ALL]),diag=np.stack(diagnostics),retries=retries,
                rms=np.array(rms),ch=np.array(CH),banks=np.array(ALL),present=np.ones(22,bool),
                id=np.array(rec["id"]),digest=np.array(run_hash),sha=np.array(rec["sha"]),
                oz=filtered[22],eog=eog,identity=np.array(identity))


def one(rec):
    dest=base/(rec["id"]+".npz")
    cached=dest.is_file()
    if not cached:
        new=separate(rec)
        validated(new,rec,run_hash,audit)
        tmp=dest.with_suffix(".tmp.npz")
        np.savez(tmp,**new)
        tmp.replace(dest)
    a,mask,err=load_checked(dest,rec,run_hash,audit)
    return rec["id"],cached,sha(dest),mask,err,float(a["identity"]),a["diag"][:,:,0].astype(np.uint8),a["retries"]


def run(args):
    pairs,info,digest,obj=check_audit(args.root,args.reference)
    d=args.root/"outputs"
    (d/"waves").mkdir(parents=True,exist_ok=True)
    origin=d/"wave_contract.json"
    if origin.is_file():
        require(json.loads(origin.read_text())==obj,"Changed implementation, use a new directory")
    else:
        as_json(origin,obj)
    jobs=pairs
    if args.smoke:
        jobs=pairs[pairs.fold.gt(0)].groupby(["state","diagnosis"]).head(2)
    elif not args.reference:
        parity=json.loads((d/"audit/parity.json").read_text())
        require(parity["digest"]==digest and parity["exact"]==8,"Pilot comparison not verified")
    records=jobs.to_dict("records")
    t=time.monotonic()
    print("START",len(records),"workers",args.workers,"fingerprint",digest,flush=True)
    table={}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,
                             initargs=(args.root,info,digest,args.reference)) as ex:
        pending={ex.submit(one,r):r["id"] for r in records}
        for future in as_completed(pending):
            try:
                name,*res=future.result()
            except Exception as exc:
                for f in pending:
                    f.cancel()
                raise RuntimeError(f"Waveform rejected {pending[future]}: {exc}") from exc
            table[name]=res
            if len(table)%20==0 or len(table)<=3 or len(table)==len(records):
                print(f"VERIFIED {len(table)}/{len(records)} elapsed={time.monotonic()-t:.1f}s "
                      f"cached={sum(r[0] for r in table.values())}",flush=True)
    seq=[table[id_] for id_ in jobs.id]
    masks=np.stack([r[2] for r in seq])
    status=np.stack([r[5] for r in seq])
    label="pilot" if args.smoke else "waves"
    adjustments=[(id_,p,int(w),CH[int(c)],freq,peak,load,final)
                 for id_,v in table.items() for p,w,c,freq,peak,load,final in v[6]]
    repairs=pd.DataFrame(adjustments,columns=["id","phase","window","ch","hz","initial_peak","reg","final_peak"])
    repairs.to_csv(d/"audit"/(label+"_ridge.csv"),index=False)
    np.savez_compressed(d/"audit"/(label+"_coverage.npz"), types=masks,status=status,
                        ids=jobs.id.to_numpy(str),channels=CH,banks=ALL,phases=list(PHASES))
    report=[]
    for j,b in enumerate(ALL):
        report.append(jobs[["id","pid","state","session","diagnosis","fold"]].assign(
            bank=b,flat=(masks[:,j]>0).sum((1,2)),constant=(masks[:,j]==2).sum((1,2)),
            min_ok=(masks[:,j]==0).sum(1).min(1),all_flat=(masks[:,j]>0).all((1,2)),
            **{ch:(masks[:,j,c]==0).sum(-1) for c,ch in enumerate(CH)}))
    pd.concat(report).to_csv(d/"audit"/(label+"_coverage.csv"),index=False)
    summary=dict(digest=digest, files={k:table[k][1] for k in jobs.id},adjusted_bins=len(repairs),
                 adjusted_records=repairs.id.nunique(),repair_sha=sha(d/"audit"/(label+"_ridge.csv")),
                 elapsed=time.monotonic()-t,max_relative_error=float(np.max([r[3] for r in seq])),
                 max_roundtrip_error=float(max(r[4] for r in seq)),flat=int((masks>0).sum()),
                 windows=int(masks.size), min_nonflat=int((masks==0).sum(2).min()),
                 candidates=int(status.size),below=int((status==1).sum()),processed=int((status==0).sum()),
                 groups=int(len(jobs)*len(PHASES)*13*len(GROUPS)), all_flat=int((masks>0).all((2,3)).sum()))
    as_json(d/"audit"/(label+".json"),summary)
    if args.compare:
        require(args.smoke and not args.reference, "Compare requires a batched pilot")
        old=args.compare/"outputs"
        stamps=json.loads((old/"audit/pilot.json").read_text())
        require(set(stamps["files"])==set(summary["files"]), "Pilot identity mismatch")
        exact=0
        for record,h in stamps["files"].items():
            name=record+".npz"
            require(sha(old/"waves"/name)==h,"Changed pilot")
            with np.load(old/"waves"/name) as ref, np.load(d/"waves"/name) as here:
                for field in ["signals","ch","id","sha","banks","diag","rms","eog","oz"]:
                    np.testing.assert_array_equal(ref[field],here[field],err_msg=f"{field}: {name}")
            exact+=1
        as_json(d/"audit/parity.json",dict(exact=exact,digest=digest,reference=stamps["digest"]))
        print("EXACT reference matches",exact,flush=True)
    print("COMPLETE", {k:v for k,v in summary.items() if k!="files"},flush=True)


if __name__=="__main__":
    import fcntl
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,default=Path.cwd())
    a.add_argument("--workers",type=int,default=8)
    a.add_argument("--smoke",action="store_true")
    a.add_argument("--reference",action="store_true")
    a.add_argument("--compare",type=Path)
    args=a.parse_args()
    with (args.root/"outputs/waves.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
