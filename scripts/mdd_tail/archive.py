"""Read-only file/diagnostic audit of historical banks. No old model training.

Flag unstable, ambiguous or nonfinite entries without permitting a training
stage to consume a failed archive. Decode candidate names as primitive strings
without executing pickle instructions in historical object arrays.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import pickletools
import zipfile

import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,GROUPS,as_json,group_check,order_check,require,sha
from scripts.icunet_pair.source import ensure_cpu
from .inventory import checked_files,parser
from .native import read,source_check,waveform

PHASES=("g0.02","g0.05","g0.1","g1")
# Observed configuration IDs, used for version isolation only. Not input parameters.
VERSION=dict(zip(PHASES+("g3.1",),(
    "ae277eaf08e9b6df1a74cee1cafbaab539ebd3f29e1c84cbfdafc29c02370d8f",
    "7127348a9983ea2d3a05b8bcea054e31783c0bf1698d4f3a7b1d86ffbf399e12",
    "1cd52d346563d722120e10f791cd3a626bc19b197deaea08c4085e648dbf1324",
    "32207ad38bb20d009e917815445b05cc8152914005d4f247360283f228216471",
    "0f931300df5e636bc34a8d9dcbdbf4906fa595d39053756995c56959682086a5"),strict=True))
FIELDS=("candidate_status","candidate_coherence","candidate_max_abs_h","phase_gate_pass_fraction",
        "candidate_fusion_weight")


def paths(raw,phase,state):
    parent=raw.parent.parent/(phase if state=="ec" else "sweep_"+phase)
    stem=raw.stem if phase!="g3.1" else raw.stem.removesuffix("_eeg")+"_g3.1"
    return [parent/(stem+"_"+end) for end in ("meta.npz","specific.edf","coherent.edf")]


def diagnostic(meta,stem,phase):
    with zipfile.ZipFile(meta) as z:
        h=io.BytesIO(z.read("candidate_keys.npy"))
        require(np.lib.format.read_magic(h)==(1,0),"Unknown saved object format")
        dims,_,dt=np.lib.format.read_array_header_1_0(h)
        require(dims==(22,) and dt.hasobject,"Unexpected group key layout")
        names=[v for op,v,t in pickletools.genops(h) if isinstance(v,str) and "::" in v]
    # The archived groups form a partition. The exact order also binds metadata columns.
    cfg=group_check()
    keys=[k+"::"+c for k,g in zip(cfg["groups"],GROUPS,strict=True) for c in g]
    order_check(names,keys)
    with np.load(meta,allow_pickle=False) as a:
        require(int(a["schema_version"])==4 and str(a["subject_id"])==stem and
                str(a["ECMAD_config_fingerprint"])==VERSION[phase],f"Mixed archive: {stem}, {phase}")
        diag=np.stack([a[f] for f in FIELDS])
    require(diag.shape==(5,10,22),"Missing candidate diagnosis")
    return diag


def audit(row):
    f=Path(row["path"])
    raw=read(f,state=row["state"],expect=row["sha"])
    source_check(raw)
    ix=raw.picks
    other=[i for i in range(len(raw.names)) if i not in ix]
    passthrough=tuple(raw.names[i] for i in other)
    config=group_check(raw.names,GROUPS,passthrough)
    x=raw.signals[:,:30000]
    rows=[];abnormal=[];flat_rows=[]
    core={k:row[k] for k in ("state","id","fold","pid","diagnosis","paired")}
    for phase in PHASES+(("g3.1",) if row["state"]=="ec" else ()):
        fm,fs,fc=paths(f,phase,row["state"])
        tag=dict(**core,phase=phase)
        meta=diagnostic(fm,f.stem,phase)
        st,coh,mag,fr,wt=meta
        require(np.isin(st,[0,1,2,3,4,5]).all(),"Unknown diagnostic status")
        s,c=[read(p,state=row["state"],component=True) for p in (fs,fc)]
        for rr in (s,c):
            order_check(rr.names,raw.names)
            require(rr.picks==ix and rr.secs==120 and rr.fs==250,"Different channel or sample order")
        require(config["targets"]==22 and config["resolved"]==4,"Unexpected channel coverage")
        item=dict(**tag,meta_sha=sha(fm),spec_sha=s.sha,coh_sha=c.sha,raw_sha=raw.sha,
                  expected_groups=40,groups=int(sum(np.any(g!=255,axis=1).sum() for g in
                  np.split(st,[7,12,17],axis=1))),present=len(raw.names),pre_gate=22,
                  model_channels=22,extra=len(other),passthrough=" ".join(passthrough),
                  processed=(st==0).sum(),below=(st==1).sum(),unstable=(st==2).sum(),
                  failed=(st==3).sum(),missing=(st==4).sum(),closed=(st==5).sum(),
                  nonfinite=int((~np.isfinite(meta)).sum()),phase_zero=int(((fr==0)&(st==0)).sum()),
                  max_abs_h=float(np.nanmax(mag)),mne_max_error=max(s.analogue_error,c.analogue_error),
                  extra_coherent_ptp=np.ptp(c.signals[other],axis=-1).max(),
                  extra_spec_error=abs(s.signals[other]-x[other]).max(),
                  reconstruction=abs(x-s.signals-c.signals).max(),
                  bound=.5*(s.step.max()+c.step.max()),raw_lsb=raw.step.max(),
                  ratio_reconstruction=float(np.max(abs(x-s.signals-c.signals)/(s.step[:,None]+c.step[:,None])*2)),
                  spec_lsb=s.step.max(),coh_lsb=c.step.max())
        for w,j in np.argwhere((st>=2)|~np.isfinite(meta).all(axis=0)):
            abnormal.append(dict(**tag,channel=CH[j],epoch=w,epoch_start_s=int(w*12),epoch_end_s=int(w*12+12),
                                **dict(zip(FIELDS,meta[:,w,j]))))
        for name,rr in (("raw",raw),("spec",s),("coh",c)):
            dat=rr.signals[ix,:30000]
            q=waveform(dat,250,CH,allow_flat=True)
            item.update({name+"_"+k:v for k,v in q.items() if not k.startswith("extra")})
            flat=np.ptp(dat.reshape(22,30,1000),axis=-1)==0
            for j,w in np.argwhere(flat):
                # For the current 12 s blocks, first 1.5 s overlap the previous block.
                # The original implementation cannot be inferred from length alone.
                b=w//3
                ids=[b-1,b] if b>0 and w%3==0 else [b]
                flags=st[ids,j];p=fr[ids,j]
                why="unresolved"
                if (flags>=2).any():why="numerical_or_missing"
                elif ((flags==1)|((flags==0)&(p==0))).all():why="gate_compatible"
                flat_rows.append(dict(**tag,channel=CH[j],bank=name,epoch4=w,t_start=4*w,
                         constant_uv=dat[j,w*1000],candidate_epochs=" ".join(map(str,ids)),
                         status=" ".join(map(str,flags)),passing=" ".join(map(str,p)),reason=why))
            item[name+"_cut_peak"]=abs(dat[:,116*250:]).max()
            item[name+"_pre_peak"]=abs(dat[:,112*250:116*250]).max()
        rows.append(item)
    return rows,abnormal,flat_rows


def old_hash(args,df,rows):
    """EC v1 hashed its metadata CSV, unlike later EO. Also pin current bytes."""
    base=args.history/"mdd_ec_cv"
    hist=pd.read_csv(base/"source_files.csv")
    cfg=json.loads((base/"run_config.json").read_text())
    lookup={}
    for r in df[df.state=="ec"].itertuples():
        raw=Path(r.path)
        root=raw.parent.parent.parent
        if args.server:
            prefix=("MDD" if r.diagnosis else "Control")
        else:
            prefix=raw.parent.parent.name
        for phase in PHASES:
            index=rows.loc[(r.id,phase)]
            fm,sp,co=paths(raw,phase,r.state)
            for src,h in ((raw,r.sha),(sp,index.spec_sha),(co,index.coh_sha)):
                rel="/".join((prefix,src.parent.name,src.name))
                lookup[rel.lower()]=h
    require(len(lookup)==len(hist),"Historical key drift")
    s=hashlib.sha256()
    for filename in hist.file:
        s.update(filename.encode())
        s.update(b"\0")
        s.update(bytes.fromhex(lookup[filename.lower()]))
    v1=sha(base/"source_files.csv")
    return {"current_content":s.hexdigest(),"historical_metadata":cfg["source_sha256"],
            "metadata_sha":v1,"metadata_matches":v1==cfg["source_sha256"],"paths":len(hist),
            "historical_content_hash_available":False}


def run(args):
    ensure_cpu()
    df,_=checked_files(args)
    rows=[];abnormal=[];flat=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(z,a,q) in enumerate(pool.map(audit,df.to_dict("records"),chunksize=3)):
            rows.extend(z);abnormal.extend(a);flat.extend(q)
            if (i+1)%200==0:print(i+1,len(abnormal),len(flat),flush=True)
    table=pd.DataFrame(rows)
    require(not table.duplicated(["id","phase"]).any() and len(table)==1064*4+534,"Archive incomplete")
    folder=args.out/"private"
    for name,data in [("archive",table),("unstable",abnormal),("flat",flat)]:
        pd.DataFrame(data).to_csv(folder/(name+".csv"),index=False,float_format="%.12g")
    info=old_hash(args,df,table.set_index(["id","phase"]).sort_index())
    print(info)
    as_json(args.out/"archive.json",dict(sources=info,rows=len(table),
        files={n:sha(folder/(n+".csv")) for n in ["archive","unstable","flat"]}))
    print(table.groupby(["state","phase"]).agg(n=("id","size"),issues=("unstable","sum"),
        valid=("coh_valid","sum"),error=("ratio_reconstruction","max"),flat=("coh_whole_flat","sum")))


if __name__=="__main__":
    p=parser()
    p.add_argument("--history",type=Path,default=Path("results"))
    run(p.parse_args())
