"""Independent non-overlapping BDF controls and de-identified EDF round trips."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,require,as_json,sha
from scripts.icunet_pair.source import ensure_cpu
from .inventory import checked_files,parser
from .native import read,source_check,waveform
from .steps import FS,F0,BOUND,locked_fit,fit_criteria,process


def plateau(r):
    """Count consecutive identical final codes common to every non-status channel.

    Physical zero need not equal digital zero, given an affine file calibration.
    Keep no-plateau records as explicit negative controls.
    """
    require(r.bdf and r.fs==F0,"Native BDF required")
    x=r.digital
    diff=x[:,::-1]!=x[:,[-1]]
    lag=np.where(diff.any(1),diff.argmax(1),x.shape[1])
    terminal=float(abs(r.signals[:,-1]).max())
    main=float(abs(r.x[:,-1]).max())
    has=bool(main<=.1 and 2<=lag.min()<=F0)
    tail=int(lag.min()) if has else 0
    boundary=x.shape[1]-tail
    mask=(x==x[:,[-1]]).all(0)
    return dict(plateau=tail,strict32=has and terminal<=.1,end_main_uv=main,
                lag_low=int(lag.min()),lag_high=int(lag.max()),
                exact_common=int((lag==lag.min()).sum()),
                end_peak_uv=terminal,repeats_elsewhere=int(mask[:boundary].sum()),
                status_distinct=int(len(np.unique(r.status))),
                true_step_s=boundary/F0 if has else np.nan)


def roundtrip(x,names,folder,label):
    """Write a fresh anonymous EDF+C from a float array, then reread by two decoders."""
    import mne
    p=Path(folder)/(label+".edf")
    info=mne.create_info(list(names),FS,"eeg")
    raw=mne.io.RawArray(x*1e-6,info,verbose="ERROR")
    mne.export.export_raw(str(p),raw,fmt="edf",physical_range="auto",verbose="ERROR")
    er=read(p,component=True)
    require(er.signals.shape==x.shape and tuple(names)==er.names,"Changed data length or order")
    waveform(er.x,FS,CH)
    return er,float(abs(er.signals-x).max())


def analyse(row):
    r=read(row["path"],expect=row["sha"])
    source_check(r)
    meta=json.loads(Path(row["path"]).with_suffix(".json").read_text())
    require(meta["SamplingFrequency"]==F0 and meta["EEGChannelCount"]==32,"Wrong BDF sidecar")
    info=plateau(r)
    lag=info["plateau"]
    x=r.signals
    end=x.shape[-1]-lag
    duration=end/F0
    a=r.picks
    # Test edge extension at fixed length as well as cropping before filtering.
    ext=x.copy()
    if lag:
        ext[:,end:]=ext[:,end-1:end]
    ret=process(x)
    held=process(ext) if lag else ret
    cut=process(x[a,:end]) if lag else ret[a]
    require(abs(cut.shape[1]-duration*FS)<=1,"Unexpected trimmed length")
    for wave in (ret[a],held[a],cut):
        waveform(wave,FS,CH)
    args,coef,dc,pred=locked_fit(ret[a])
    delta=ret[a,-BOUND*FS:]-held[a,-BOUND*FS:]
    # Offset at the last real sample, before the first zero-code sample.
    offset=x[a,end-1]-x[a,-1]
    width=end//2
    sl=slice(width-4*FS,width)
    y=ret[a];z=held[a]
    info.update(id=row["id"],pid=row["pid"],seconds=r.secs,sha=r.sha,
                instrument=meta["Manufacturer"],ref=meta["EEGReference"],software=meta["SoftwareFilters"],
                true_dc_uv=float(abs(offset).max()),read_error_uv=r.analogue_error,
                dcpred_err_uv=float(abs(coef-offset).max()) if lag else np.nan,
                dcrms_rel=float(np.linalg.norm(coef-offset)/max(np.linalg.norm(offset),1e-20)) if lag else np.nan,
                native_jump_uv=float(abs(offset).max()),native_pre_slope_uv=float(abs(np.diff(x[a,end-4*F0:end])).max()),
                pred_lag_error=int(args["lag_500"]-lag) if lag else np.nan, strong=fit_criteria(args),
                actual_pre_prediction=float(args["explained_before"]),candidate_lag=int(args["lag_500"]),
                max_retained_before_uv=float(abs(y[:,sl]).max()),max_held_before_uv=float(abs(z[:,sl]).max()),
                max_cropped_uv=float(abs(cut[:,-4*FS:]).max()),
                max_retained_uv=float(abs(y[:,-4*FS:]).max()),max_held_uv=float(abs(z[:,-4*FS:]).max()),
                max_term_delta=float(abs(delta).max()),score_delta=float(1-np.sum((delta-pred)**2)/max(1e-30,np.sum(delta**2))) if lag else np.nan,
                earlier_delta_uv=float(abs(y[:,:width-6*FS]-z[:,:width-6*FS]).max()),
                precursor_delta_uv=float(abs((y-z)[:,width-4*FS:width-25]).max()))
    if r.secs>=120:
        for k,v in {"retain":y,"hold":z}.items():
            info[k+"_cut_uv"]=float(abs(v[:,116*FS:120*FS]).max())
    with TemporaryDirectory(prefix="tail_roundtrip_") as tmp:
        for key,inp in (("retain",ret),("hold",held)):
            result,err=roundtrip(inp,r.names,tmp,key)
            info[key+"_export_error_uv"]=err
            info[key+"_export_lsb"]=float(result.step.max())
            info[key+"_export_ratio"]=err/result.step.max()
            info[key+"_before"]=float(abs(inp[a,-4*FS:]).max())
            info[key+"_after"]=float(abs(result.x[:,-4*FS:]).max())
    return info


def run(args):
    ensure_cpu()
    _,bdf=checked_files(args)
    dest=args.out/"private/bdf_controls.csv"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        df=pd.DataFrame(pool.map(analyse,bdf,chunksize=3))
    require(len(df)==len(bdf) and df.id.is_unique,"BDF controls lost")
    df.to_csv(dest,index=False,float_format="%.12g")
    as_json(args.out/"bdf.json",dict(sha=sha(dest),n=len(df),verified=sha(args.out/"private/preflight.csv")))
    print(df.groupby(["seconds",df.plateau.gt(0)]).agg(n=("id","size"),strong=("strong","sum"),
        known=("pred_lag_error",lambda d:sum(d==0)),control=("max_cropped_uv","median"),
        retained=("max_retained_uv","median"),held=("max_held_uv","median"),export=("retain_export_error_uv","max")))


if __name__=="__main__":
    run(parser().parse_args())
