"""Isolate the effect of the old EDF quantization grid on a fixed early interval.

The first eight historical blocks end at 96 s and have at most 1.5 s of
right context. The only change across encoding arms is the rounding grid.
A separate linear perturbation assay tracks the last block into earlier
4-second epochs, using the raw masks of the other historical pipelines.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import monotonic
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scripts.icunet_pair.features import profile
from scripts.icunet_pair.protocol import CH,NAMES,sha,as_json,group_check,require,order_check
from . import legacy_wave as lw
from . import legacy_features as lf
from . import legacyproof,steps,native
from .archive import PHASES,diagnostic,paths
from .legacy_wave import FS,EPOCH,HALF,BANKS
from .inventory import parser

ARMS=("precision","export_grid","early_grid")
WIDTH=96*FS


def inputs(args):
    df,contract,sig=lf.read_rows(args)
    spec=dict(origin=sig,arms=ARMS,length=WIDTH,code=sha(__file__),order=BANKS)
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    return df,spec,digest


def transform(x,y,level):
    """Only voltage differences between two *validated* transformed inputs are of interest."""
    import mne
    if level=="native":
        return x,y
    method="iir" if level=="classifier" else "fir"
    stack=np.concatenate([x,y],axis=0)
    v=mne.filter.filter_data(stack,250.,1.,45.,method=method,verbose="ERROR")
    if level=="classifier":
        v=mne.filter.resample(v,up=1,down=2,npad="auto",pad="auto",verbose="ERROR")
    require(np.isfinite(v).all(),"Bad downstream data")
    return np.split(v,2,axis=0)


def include(r,fields,dc):
    """The historical mask used the complete raw record before truncating to the first 120 s."""
    x=r.x
    y=steps.remove(x,fields,dc)
    out=[]
    for level in ("classifier","cluster","native"):
        old,_=transform(x,y,level)
        n=125 if level=="classifier" else 250
        native.waveform(old,n,CH,seconds=120)
        peak=abs(old[:,:120*n]).reshape(22,30,-1).max((0,2))
        out.append(peak<=200)
    return np.stack(out)


def drift(v,u):
    """Estimate within-bank RMS difference and relative L2 on identical time intervals."""
    result=[]
    require(v.shape==u.shape==(9,22,30000) and np.array_equal(v[:,:,:108*FS],u[:,:,:108*FS]),
            "Earlier block changed")
    # Avoid unnecessarily large temporary FFT arrays in a shared CPU environment.
    for level in ("classifier","cluster","native"):
        z=[]
        for b in range(len(v)):
            x,y=transform(v[b]*1e6,u[b]*1e6,level)
            for waves in (x,y):
                native.waveform(waves,125 if level=="classifier" else 250,CH,allow_flat=b>0)
            s=x.reshape(22,30,-1);d=s-y.reshape(22,30,-1)
            rms=lambda a:np.sqrt(np.mean(a*a,axis=(0,2)))
            z.append(np.stack([rms(d),rms(s)]))
        result.append(np.stack(z))
    return np.stack(result)


def two_banks(x,y):
    """No control arm can use files affected by the original numerical rejection."""
    require(np.array_equal(x[:,:112*FS],y[:,:112*FS]) and x.shape==y.shape==(22,30000),
            "Change pre-dates the intervention")
    blocks=[]
    for i in range(10):
        lo=max(0,i*EPOCH-HALF);hi=min(30000,(i+1)*EPOCH+HALF)
        blocks.append(lw.block(x[:,lo:hi]))
    prior=lw.combine(blocks,0)
    revised=blocks[:-1]+[lw.block(y[:,-EPOCH-HALF:])]
    all_diag=[];rows=[];wave=[]
    for a,(items,raw) in enumerate(((blocks,x),(revised,y))):
        diag=np.stack([b[2] for b in items],axis=2)
        changes=[(i,*row) for i,b in enumerate(items) for row in b[3]]
        data,mask=lw.assess(raw,lw.combine(items,1),diag,changes,FS)
        require((~mask).any((1,2)).all(),"Empty waveform")
        all_diag.append(diag)
        rows.extend([(a,*q) for q in changes])
        wave.append(data)
    return wave,np.stack(all_diag),np.array(rows,dtype=float).reshape(-1,8),prior


def quantize(x,step,location):
    """Use the actual voltage grid. Never clip an out-of-range value after a numerical repair."""
    codes=np.rint((x-location)/step)
    y=codes*step+location
    require(np.max(abs(x-y)/step)<.50001,"Error exceeds half a quantum")
    return y,int((abs(codes)>32767).sum())


def grids(row,high,prior,diag):
    """All three arms use the same early samples in microvolts."""
    f=Path(row["path"])
    new=high[:,:,:WIDTH]*1e6
    banks=np.stack([new.copy() for _ in ARMS])
    log=[];hashes=[]
    for j,g in enumerate(PHASES):
        fm,fs,fc=paths(f,g,row["state"])
        d=diagnostic(fm,f.stem,g)
        require(np.array_equal(diag[j,0],d[0]) and np.allclose(diag[j,1:],d[1:],rtol=1.e-8,atol=1.e-6),
                "Archived candidate history differs")
        for b,file in ((2*j+1,fs),(2*j+2,fc)):
            u=native.read(file,state=row["state"],component=True,compare=False)
            source=prior[j]*1e6 if b%2==0 else (high[0]-prior[j])*1e6
            step=u.step[u.picks,None]
            intercept=u.location[u.picks,None]
            require(len(np.unique(step))==1 and len(np.unique(intercept))==1,"Nonuniform EEG scale")
            err=abs(u.x-source)/step
            require(err.max()<.5001,"Not the source of the archived EDF")
            v=new[b];low,upper=v.min(),v.max()
            use_step=(upper-low)/65534.
            require(use_step>0,"No dynamic range")
            banks[1,b],outside=quantize(v,step,intercept)
            banks[2,b],affected=quantize(v,use_step,(low+upper)*.5)
            require(affected==0,"Incorrect short grid")
            different=(abs(banks[1,b]-u.x[:,:WIDTH])>1e-6)
            if not (diag[j,0,:8]==2).any():
                require(not different.any(),"Early EDF integer cell mismatch")
            # Absolute difference of two observed samples. A one-code spacing can be visible
            # in the interior even without reading the physical range from the header.
            adc=u.digital[u.picks]
            lowest=np.diff(adc[:,10*FS:90*FS],axis=1).astype(np.int64)
            delta=abs(lowest)
            minimum=int(delta[delta>0].min())
            check_end=np.max(abs(adc[:,116*FS:]))==32767
            tail_span=float(np.ptp(u.x[:,116*FS:])/(65534*step[0,0]))
            rho=lambda z:float(np.linalg.norm(z-v)/np.linalg.norm(v))
            log.append([float(step[0,0]),float(use_step),rho(banks[1,b]),rho(banks[2,b]),
                         int(different.sum()),outside,minimum,check_end,tail_span,err.max()])
            hashes.append([sha(fm),u.sha])
    return banks,np.array(log),np.array(hashes)


def check_decimation(v,model,pre,post,measure):
    """Require an exact two-code oscillation including the FIR context.

    A length-41, factor-2 decimator repeatedly sees the same input when
    the waveform is strictly periodic at two samples. Do not conflate this
    with a pre-existing flat signal or silently fill any missing channel.
    """
    new=post&~pre
    length=v.shape[-1]//24
    for j,b,c,w in np.argwhere(new):
        msg=f"Unexplained decimation loss {ARMS[j]} {BANKS[b]} {CH[c]} at {w*4} s"
        require(j>0 and b in (2,4,6,8) and measure is not None and 0<w<23,msg)
        support=v[j,b,c,w*length-20:(w+1)*length+20]
        step=measure[b-1,j-1]
        require(np.array_equal(support[:-2],support[2:]) and np.ptp(support)>0 and
                abs(np.ptp(support)/step-1)<1.e-7,msg)
        # Recreate the output with only the two codes. Test in double precision.
        simulated=resample_poly(np.tile(support[:2],length),1,2)[length//4:3*length//4]
        y=model[j,b,c,w*length//2:(w+1)*length//2]
        require(y.shape==simulated.shape and np.ptp(y)==0 and np.array_equal(y,simulated),msg)
    return new


def validate_early(v,measure=None):
    """Account for native gates, quantization and exactly verified decimation losses."""
    require(v.shape==(3,9,22,WIDTH) and np.isfinite(v).all(),"Wrong voltage lattice")
    flat=lambda a:np.ptp(a.reshape(3,9,22,24,-1),axis=-1)==0
    pre=flat(v)
    require(not pre[0,0].any() and not pre[0,1::2].any(),"Flat pre-quantized source")
    y=resample_poly(v,1,2,axis=-1)
    model=y.astype(np.float32)
    post=flat(model)
    require(np.isfinite(model).all() and
            (~pre).any((2,3)).all() and (~post).any((2,3)).all(),"Filter degeneration")
    check_decimation(v,y,pre,post,measure)
    z=v.reshape(3,9,22,24,-1)[:,:,:,:,0]
    constant=pre&(z!=0)
    gate=pre&pre[:1]
    rounded=pre&~pre[:1]
    require(not (gate[0]&constant[0]).any() and not rounded[0].any() and
            np.array_equal(pre,gate|rounded),"Unknown flat signal")
    return model,np.stack([pre,constant,post,gate,rounded])


def extract(row):
    r,x=legacyproof.source(row)
    fields,_,dc,_=steps.locked_fit(r.x)
    require(fields["lag_500"]==row["lag_500"] and steps.fit_criteria(fields)==row["strong"],
            "Intervention drift")
    extended=r.x*1e-6
    extended[:,:30000]=x
    y=steps.remove(extended,fields,dc)[:,:30000]
    wave,diagnostics,retries,prior=two_banks(x,y)
    v,measure,source=grids(row,wave[0],prior,diagnostics[0])
    m,masks=validate_early(v,measure)
    profiles=np.stack([np.stack([profile(w) for w in branch]) for branch in m])
    require(np.isfinite(profiles).all() and np.all(profiles[:,0]==profiles[0,0]) and
            np.allclose(profiles[:,:,5:198:9],m.astype(float).var(3),rtol=2.e-5,atol=1.e-22),
            "Features changed input axes")
    measures=np.stack([lf.spectral(z)[0] for z in m])
    effect=drift(*wave) if row["state"]=="ec" else np.empty((0,9,2,30))
    keep=include(r,fields,dc) if row["state"]=="ec" else np.empty((0,30),bool)
    return dict(X=profiles,share=measures,flats=masks,diag=diagnostics,retries=retries,
                measure=measure,effect=effect,keep=keep,sources=source)


def work(job):
    row,dest,sig=job
    f=dest/(row["id"]+".npz")
    note=f.with_suffix(".json")
    if not note.is_file():
        data=extract(row)
        tmp=f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**data,sig=sig,id=row["id"],sha=row["sha"],ch=CH,banks=BANKS,
                            names=NAMES,arms=ARMS)
        tmp.replace(f)
        as_json(note,dict(sha=sha(f),sig=sig))
    receipt=json.loads(note.read_text())
    require(receipt["sig"]==sig and receipt["sha"]==sha(f),"Unsealed early assay")
    with np.load(f,allow_pickle=False) as z:
        order_check(z["ch"]);order_check(z["arms"],ARMS)
        order_check(z["banks"],BANKS);order_check(z["names"],NAMES)
        require(str(z["sig"])==sig and str(z["id"])==row["id"] and str(z["sha"])==row["sha"],
                "Changed record")
        a={k:z[k] for k in ("X","share","flats","diag","retries","measure","effect","keep","sources")}
    d=a["diag"][:,:,0]
    require(np.isfinite(a["diag"]).all() and d.shape==(2,4,10,22) and np.isin(d,[0,1,2]).all()
            and set(map(tuple,np.argwhere(d==2)))=={tuple(map(int,v[[0,2,1,3]])) for v in a["retries"]}
            and all(u>50 and load>1.e-4 and after<=50 for *_,u,load,after in a["retries"])
            and a["X"].shape==(3,9,333) and np.isfinite(a["X"]).all()
            and a["flats"].shape==(5,3,9,22,24) and (~a["flats"][2]).any((2,3)).all()
            and a["measure"][:,9].max()<.5001 and np.isfinite(a["effect"]).all(),
            "Lattice audit failed")
    return a,receipt["sha"]


def coverage(df,a):
    table=[]
    for (state,fold),part in df.groupby(["state","fold"]):
        for b,name in enumerate(BANKS):
            for j,arm in enumerate(ARMS):
                for k,stage in enumerate(("pre","constant","model","gate","rounding","decimation")):
                    if stage=="decimation":
                        flat=a["flats"][part.index,2,j,b]&~a["flats"][part.index,0,j,b]
                    else:
                        flat=a["flats"][part.index,k,j,b]
                    v=~flat
                    blank=flat.all((1,2))
                    table.append(dict(state=state,fold=fold,bank=name,arm=arm,stage=stage,
                        records=len(part),people=part.pid.nunique(),count_flat=flat.sum(),denominator=flat.size,
                        lowest=v.sum(1).min(),blank=blank.sum(),blank_people=part.pid[blank].nunique(),
                        **dict(zip(CH,v.sum((0,2))))))
    return pd.DataFrame(table)


def checked(args):
    df,spec,sig=inputs(args)
    base=args.out/"lattice"
    q=json.loads((base/"sealed.json").read_text())
    require(q["sig"]==sig and all(sha(base/k)==v for k,v in q["files"].items()),"Changed lattice inputs")
    with np.load(base/"features.npz",allow_pickle=False) as f:
        order_check(f["ch"]);order_check(f["arms"],ARMS)
        order_check(f["banks"],BANKS);order_check(f["names"],NAMES)
        require(np.array_equal(f["ids"],df.id),"Clock order drift")
        a={k:f[k] for k in f.files}
    pd.testing.assert_frame_equal(coverage(df,a),pd.read_csv(base/"coverage.csv"),check_dtype=False,check_exact=True)
    require(q["unresolved"]==0 and np.isfinite(a["X"]).all() and np.isfinite(a["diag"]).all()
           and a["effect"].shape==(534,3,9,2,30) and a["keep"].shape==(534,3,30),"Bad lattice state")
    return df,a,q


def run(args):
    df,spec,sig=inputs(args)
    base=args.out/"lattice"
    dest=args.out/"private/lattice"/sig
    dest.mkdir(exist_ok=True,parents=True)
    base.mkdir(exist_ok=True,parents=True)
    pick=df
    if args.smoke:
        pick=pd.concat([df.groupby(["state","diagnosis"]).head(1),df[~df.strong]]).drop_duplicates("id")
    elif args.limit:
        require(0<args.limit<len(df),"Not a partial run")
        pick=df.head(args.limit)
    data=[];hashes={};retries=[]
    jobs=[(row,dest,sig) for row in pick.to_dict("records")]
    start=monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(q,checksum) in enumerate(pool.map(work,jobs)):
            uid=jobs[i][0]["id"]
            hashes[uid]=checksum
            retries.extend((uid,*v) for v in q["retries"])
            data.append(q)
            if i==0 or (i+1)%25==0 or i+1==len(jobs):
                print("VERIFIED",i+1,len(jobs),len(retries),round(monotonic()-start,1),flush=True)
    if args.smoke or args.limit:
        return
    a={k:np.stack([row[k] for row in data if row[k].size]) for k in data[0] if k!="retries"}
    np.savez(base/"features.npz",**a,ids=df.id.to_numpy(str),ch=CH,arms=ARMS,names=NAMES,banks=BANKS)
    coverage(df,a).to_csv(base/"coverage.csv",index=False)
    pd.DataFrame(retries,columns=["id","intervention","epoch","phase_index","lead_index","frequency","before",
                 "loading","after"]).to_csv(base/"retries.csv",index=False)
    as_json(base/"hashes.json",hashes)
    as_json(base/"sealed.json",dict(sig=sig,contract=spec,unresolved=0,run_seconds=monotonic()-start,
            files={n:sha(base/n) for n in ("features.npz","coverage.csv","retries.csv","hashes.json")}))
    checked(args)
    print("SEALED",len(jobs),len(retries),flush=True)


if __name__=="__main__":
    p=parser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--limit",type=int)
    run(p.parse_args())
