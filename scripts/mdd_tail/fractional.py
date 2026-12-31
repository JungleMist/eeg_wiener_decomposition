"""Can writing a fractional final second, without any upstream zero pad, make a spike?

New anonymous 26-channel EDF files are created inside a temporary directory.
The annotation-aware readback deliberately differs from the no-extra-TAL audit
of target files. No new annotations are inferred for the target recordings.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import warnings
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH, require, order_check, map_channels, sha, as_json
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.study import write_tables
from .steps import process, FS
from .native import EEG, read, source_check, waveform
from .bridge import plateau
from .inventory import parser, checked_files


def export(y, path):
    import mne
    names=EEG
    picks=map_channels(names,CH)
    order_check(tuple(names[j] for j in picks),CH)
    n=y.shape[1]
    require(len(names)==y.shape[0] and n%FS and np.isfinite(y).all(),"Need a partial final second")
    waveform(y[picks],FS,CH)
    raw=mne.io.RawArray(y*1.e-6,mne.create_info(list(names),FS,"eeg"),verbose="ERROR")
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter("always")
        mne.export.export_raw(str(path),raw,fmt="edf",physical_range="auto",verbose="WARNING")
    pad=FS-n%FS
    expected=np.pad(y,((0,0),(0,pad)),mode="edge")
    with mne.io.read_raw_edf(path,preload=False,verbose="ERROR") as f:
        order_check(f.ch_names,names)
        require(f.n_times==n+pad and f.info["sfreq"]==FS,"Unexpected number of output samples")
        v=f.get_data()*1e6
        tags=f.annotations
        mark=bool(len(tags)==1 and tags.description[0]=="BAD_ACQ_SKIP" and
                   abs(tags.onset[0]-n/FS)<1.e-5 and abs(tags.duration[0]-pad/FS)<1.e-5)
    qc=waveform(v[picks],FS,CH)
    # Check the raw 16-bit payload and the corresponding physical grid as well.
    b=path.read_bytes()
    ns=len(names)+1
    head=int(b[184:192]); duration=int(b[236:244])
    require(head==256*(ns+1) and duration*FS==n+pad,"Padding length changed")
    def entries(index):
        start=256+ns*index
        return [float(b[i:i+8]) for i in range(start,start+8*ns,8)]
    width=np.asarray(entries(216),int)
    require(np.all(width[:-1]==FS),"Channel sampling rate changed")
    data=np.frombuffer(b,dtype="<i2",offset=head).reshape(duration,width.sum())
    d=data[:,:-width[-1]].reshape(duration,len(names),FS).transpose(1,0,2).reshape(len(names),-1)
    lo,hi,dlo,dhi=[np.asarray(entries(j)[:-1])[:,None] for j in (104,112,120,128)]
    scale=(hi-lo)/(dhi-dlo)
    x=(d-dlo)*scale+lo
    require(abs(v-x).max()<1.e-6 and mark and np.all(d[:,n:]==d[:,n-1:n]),
            "Unexpected ADC extension or annotation")
    err=float(abs(v-expected).max())
    err_ratio=float((abs(v-expected)/scale).max())
    require(err_ratio<.5001,"Export error exceeds half a count")
    max4=lambda a:float(abs(a[picks,-FS*4:]).max())
    return dict(pad=pad,mark=mark,identical_codes=int((d[:,n:]==d[:,n-1:n]).all(1).sum()),
            log_edge=any("edge values" in str(w.message) for w in logs),
            before=max4(y),aligned_before=max4(expected),after=max4(v),
            extension=float(abs(v[picks,n:]).max()),roundtrip=err,error_lsb=err_ratio,
            delta_peak=max4(v)-max4(expected),total=qc["total"],valid=qc["valid"])


def experiment(item):
    row,lag,baseline=item
    r=read(row["path"],expect=row["sha"],compare=False)
    source_check(r)
    order_check(r.names[:len(EEG)],EEG)
    require(lag==plateau(r)["plateau"] and lag>=2,"Plateau mismatch")
    y=process(r.signals[:len(EEG),:-lag])
    with TemporaryDirectory(prefix="fractional_anonymous_") as tmp:
        q=export(y, Path(tmp)/"check.edf")
    require(abs(baseline-q["before"])<1e-5,"Samples changed before EDF output")
    return dict(id=row["id"],**q)


def inputs(args):
    _,rows=checked_files(args)
    root=args.out
    p=root/"private/bdf_controls.csv"
    info=json.loads((root/"bdf.json").read_text())
    require(info["sha"]==sha(p),"Changed platform control source")
    old=pd.read_csv(p).set_index("id")
    jobs=[(r,int(old.at[r["id"],"plateau"]),old.at[r["id"],"max_cropped_uv"])
          for r in rows if old.at[r["id"],"plateau"]>0]
    require(len(jobs)==598,"Unexpected positive control set")
    return jobs,info


def run(args):
    ensure_cpu()
    jobs,info=inputs(args)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        table=pd.DataFrame(pool.map(experiment,jobs,chunksize=4))
    out=args.out/"fractional"
    out.mkdir(exist_ok=True)
    p=args.out/"private/fractional.csv"
    table.to_csv(p,index=False,float_format="%.12g")
    high=lambda field:int((table[field]>200).sum())
    d=dict(n=len(table),edge=table.log_edge.sum(),skip=table.mark.sum(),min_pad=table["pad"].min(),
           max_pad=table["pad"].max(),held=table.identical_codes.sum(),prior_high=high("before"),
           aligned_high=high("aligned_before"),final_high=high("after"),
           upward=((table.before<=200)&(table.after>200)).sum(),
           max_error=table.roundtrip.max(),max_error_lsb=table.error_lsb.max(),
           valid=table.valid.sum(),total=table.total.sum(),median=table.after.median())
    write_tables(out,dict(results=[d]))
    as_json(out/"receipt.json",dict(code=sha(__file__),source=info,files_removed=True,
        libs={x:version(x) for x in ("edfio","mne","numpy","scipy")},individual=sha(p),
        hashes={"results.csv":sha(out/"results.csv")}))
    print("COMPLETE",d)


if __name__=="__main__":
    run(parser().parse_args())
