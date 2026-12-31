"""Cross the fitted stop response and the historical component grid.

The original 529 EC visits and the 15,314 accepted windows stay fixed. The
0.02-rad C was chosen by the old development run. Quantization is a *same*
grid intervention including its original offset, with no added clipping.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,NAMES,order_check,group_check,require,sha,as_json
from . import masked,lattice,legacyproof,steps,native,archive,legacy_wave as lw
from .inventory import parser

CELLS=("present_grid","present_float","removed_grid","removed_float")
WAVES=("raw","s","c","encoded","raw_sub","s_sub","c_sub","encoded_sub")
SELECT=(3,2,7,6)


def setup(args):
    require(args.server,"Use 3090 CPUs")
    d,_,source=masked.inputs(args)
    g=group_check()
    require(g["planned"]==g["resolved"]==4 and g["targets"]==22 and lw.PHASES[0]=="g0.02",
            "Earlier masked study definition changed")
    _,_,info,proof=masked.checked(args)
    b=args.out/"lattice"
    h=json.loads((b/"sealed.json").read_text())
    require(source==info["sig"] and h["sig"]==lattice.inputs(args)[-1] and
        all(sha(b/k)==v for k,v in h["files"].items())
        and h["unresolved"]==0 and proof.missing.sum()==0,"Input proof incomplete")
    with np.load(b/"features.npz",allow_pickle=False) as old:
        order_check(old["ch"]);order_check(old["banks"],lw.BANKS)
        index=pd.Index(old["ids"]).get_indexer(d.id)
        require(index.min()>=0 and len(np.unique(index))==529,"Unknown visit")
        masks=old["keep"][index,0]
        diag=old["diag"][index]
        require(np.array_equal(masks,np.asarray([list(x) for x in d["mask"]],dtype="i1"))
                and masks.sum()==15314 and masks[:,-1].sum()==8,"Mask mismatch")
    d=d.copy()
    d["prior_diag"]=[sha256(x.tobytes()).hexdigest() for x in diag]
    d["prior_retry"]=(diag[:,0,0,0]==2).sum((1,2))
    require(d.prior_retry.sum()==1 and not (diag[:,1,0,0]==2).any() and d.strong.sum()==528,
            "Unexpected archive or subtraction outlier")
    spec=dict(design=source,parents=[sha(b/"sealed.json"),sha(args.out/"masked/sealed.json")],
              code=sha(__file__),groups=g,params=info["spec"]["params"],waveforms=WAVES,cells=CELLS,
              dependencies={Path(m.__file__).name:sha(m.__file__) for m in
                            (masked,lattice,legacyproof,steps,native,archive,lw)})
    sig=sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    return d,masks,spec,sig


def variants(r,x,row):
    fields,_,unit,_=steps.locked_fit(r.x)
    require(fields["lag_500"]==row["lag_500"] and steps.fit_criteria(fields)==row["strong"],
            "Template differs from timing audit")
    extended=r.x*1.e-6
    extended[:,:30000]=x
    y=steps.remove(extended,fields,unit)[:,:30000]
    wave,diag,retries,prior=lattice.two_banks(x,y)
    require(sha256(diag.tobytes()).hexdigest()==row["prior_diag"] and
            np.array_equal(wave[0][:,:,:27000],wave[1][:,:,:27000]),
            "Reconstructed components disagree with the original precision experiment")
    meta,s,c=archive.paths(Path(row["path"]),"g0.02","ec")
    require(sha(meta)==row["meta"],"Changed metadata")
    u,v=[native.read(p,state="ec",component=True,expect=row[k],compare=False) for p,k in
                ((s,"spec"),(c,"coh"))]
    order_check(u.names,r.names);order_check(v.names,r.names)
    scaling=[]
    for component,float_uv in ((u,(x-prior[0])*1.e6),(v,prior[0]*1.e6)):
        delta=component.step[component.picks]
        require(component.x.shape==(22,30000) and np.ptp(delta)==0 and
                np.ptp(component.location[component.picks])==0 and
                np.max(abs(component.x-float_uv)/delta[:,None])<.5001,"Historical rounding drift")
        scaling.append(delta[0])
    shift=v.location[v.picks[0]]
    data=[];overflow=[]
    for src in wave:
        a,b,d=src[:3]*1.e6
        q,n=masked.rounded(d,scaling[1],shift)
        require(np.max(abs((a-b)-d))<1.e-6,"Loss of S+C additivity")
        data.extend((a,b,d,q))
        overflow.append(n)
    data=np.asarray(data)
    different=np.abs(data[3]-v.x)>1.e-6
    require((row["prior_retry"] or not different.any()) and
            not different[:, :27000].any() and not different[1:].any() and
            np.array_equal(data[3,:,:27000],data[7,:,:27000]) and
            (row["strong"] or np.array_equal(data[:4],data[4:])),
            "Changes outside the documented Fp1 repair or assigned intervention")
    return data,np.array(overflow),diag,np.asarray(scaling),int(different.sum()),len(retries)


def validate_signal(data,filtered,keep):
    require(data.shape==(8,22,30000) and filtered.shape==(8,22,15000) and
            np.isfinite(data).all() and np.isfinite(filtered).all() and
            keep.shape==(30,) and keep.sum()>=5,"Invalid time support")
    a=data.reshape(8,22,30,1000)
    z=filtered.reshape(8,22,30,500)
    flat=np.ptp(a,axis=3)==0
    gate=flat.copy()
    gate[[3,7]]=flat[[2,6]]
    quantization=flat&~gate
    # The exact pre-quantization masks and contributing window statuses
    # were checked by legacy_wave.assess in both calls in two_banks.
    require(not flat[[0,1,4,5]].any() and np.all(flat[gate]) and
            not quantization[[0,1,2,4,5,6]].any() and not (np.ptp(z,axis=3)==0).any()
            and (~flat[:,:,keep]).any((1,2)).all(),"Unexplained flat channel or empty signal")
    return np.stack((flat,flat&(a[:,:,:,0]==0),np.ptp(z,axis=3)==0,gate,quantization))


def extract(row):
    r,x=legacyproof.source(row)
    require(group_check(r.names,passthrough=tuple(k for k in r.names if k not in CH))["resolved"]==4
            and len(r.names)==32,"Incorrect EC channel layout")
    used=abs(masked.resample(r.x)[:,:15000]).reshape(22,30,500).max((0,2))<=200.
    require("".join(map(str,used.astype(int)))==row["mask"],"Original accepted windows changed")
    data,overflow,diag,spacing,diff,nfix=variants(r,x,row)
    filtered=masked.resample(data.reshape(-1,30000)).reshape(8,22,15000)
    qc=validate_signal(data,filtered,used)
    z=filtered.reshape(8,22,30,500)
    x=np.stack([np.stack([masked.feature(z[j,:,k]) for j in SELECT]) for k in np.flatnonzero(used)])
    return dict(X=x,keep=used,qc=qc,step=spacing,changed=diff,overflow=overflow,repairs=nfix,
                diag=diag[:,:,0],digest=np.frombuffer(bytes.fromhex(row["prior_diag"]),np.uint8))


def load(job):
    row,folder,sig=job
    key=row["id"]
    p=folder/(key+".npz")
    note=p.with_suffix(".json")
    if not note.exists():
        x=extract(row)
        stage=p.with_suffix(".tmp.npz")
        np.savez(stage,**x,key=key,signature=sig,ch=CH,names=NAMES,arms=CELLS,banks=WAVES)
        stage.replace(p)
        as_json(note,dict(sig=sig,sha=sha(p)))
    h=json.loads(note.read_text())
    require(h["sig"]==sig and h["sha"]==sha(p),"Changed intervention cache")
    with np.load(p,allow_pickle=False) as a:
        order_check(a["ch"]);order_check(a["names"],NAMES)
        order_check(a["arms"],CELLS);order_check(a["banks"],WAVES)
        require(str(a["key"])==key and str(a["signature"])==sig and
                a["digest"].tobytes().hex()==row["prior_diag"],"Incorrect row or fit hash")
        v={k:a[k] for k in ("X","keep","qc","step","changed","overflow","repairs","diag")}
    keep=v["keep"]
    require("".join(map(str,keep.astype(int)))==row["mask"] and
           v["qc"].shape==(5,8,22,30) and not v["qc"][2].any() and
           np.array_equal(v["qc"][0],v["qc"][3]|v["qc"][4]) and
           np.isin(v["diag"],[0,1,2]).all() and np.all(v["step"]>0)
           and (v["diag"][:,0]==2).sum()==row["prior_retry"] and
           v["X"].shape==(keep.sum(),4,333) and np.isfinite(v["X"]).all(),
           "Incomplete features or signal coverage")
    return key,h["sha"],v


def coverage(d,a):
    table=[]
    for fold,part in d.groupby("cv"):
        ix=part.index
        keep=a["keep"][ix]
        for j,bank in enumerate(WAVES):
            native,zero,post,gate,quant=a["qc"][ix,:,j].transpose(1,0,2,3)
            for stage,flat in (("native",native),("model",post)):
                v=(~flat)&keep[:,None,:]
                table.append(dict(fold=fold,bank=bank,stage=stage,people=part.pid.nunique(),n=len(ix),
                     windows=keep.sum(),denominator=keep.sum()*22,nonflat=v.sum(),
                     zero=(zero&keep[:,None,:]).sum() if stage=="native" else 0,
                     constant=(native&~zero&keep[:,None,:]).sum() if stage=="native" else 0,
                     suppressed=(gate&keep[:,None,:]).sum() if stage=="native" else 0,
                     rounded=(quant&keep[:,None,:]).sum() if stage=="native" else 0,
                     min_channels=v.sum(1)[keep].min(),blank=(~v.any((1,2))).sum(),
                     **dict(zip(CH,v.sum((0,2))))))
    return pd.DataFrame(table)


def verify(d,u,masks):
    require(np.array_equal(masks,u["keep"]) and u["X"].shape==(15314,4,333)
            and np.isfinite(u["X"]).all() and u["diag"].shape==(529,2,4,10,22)
            and np.isin(u["diag"],[0,1,2]).all() and (u["diag"][:,:,0]==2).sum()==1
            and not (u["diag"][:,:,0]==1).any() and u["changed"].astype(bool).sum()<=1
            and not u["qc"][:,2].any(),"Changed intervention design")
    coverage_rows=coverage(d,u)
    require((coverage_rows.blank==0).all() and coverage_rows[list(CH)].sum(1).eq(coverage_rows.nonflat).all()
         and (coverage_rows.nonflat+coverage_rows.zero+coverage_rows.constant==coverage_rows.denominator).all()
         and (coverage_rows.nonflat+coverage_rows.suppressed+coverage_rows.rounded==coverage_rows.denominator).all(),
         "Unresolved amplitude status")
    return coverage_rows


def checked(args):
    d,masks,spec,sig=setup(args)
    folder=args.out/"factorial"
    note=json.loads((folder/"sealed.json").read_text())
    require(note["sig"]==sig and all(sha(folder/k)==h for k,h in note["files"].items()),
            "Changed factorial pack")
    with np.load(folder/"pack.npz",allow_pickle=False) as a:
        order_check(a["ch"]);order_check(a["names"],NAMES)
        order_check(a["arms"],CELLS);order_check(a["banks"],WAVES)
        require(np.array_equal(a["ids"],d.id),"Visit order mismatch")
        u={k:a[k] for k in ("keep","qc","overflow","changed","diag","step","repairs","X")}
    qc=verify(d,u,masks)
    pd.testing.assert_frame_equal(qc,pd.read_csv(folder/"coverage.csv"),check_dtype=False,check_exact=True)
    return d,u,sig,spec,qc


def run(args):
    d,masks,spec,sig=setup(args)
    folder=args.out/"factorial"
    dest=args.out/"private/factorial"/sig
    dest.mkdir(parents=True,exist_ok=True)
    folder.mkdir(exist_ok=True)
    use=d
    if args.smoke:
        use=pd.concat((d.groupby(["diagnosis","seconds"]).head(1),d[~d.strong],d[d.prior_retry>0],
                       d[d["mask"].str[-1]=="1"].head(1))).drop_duplicates("id")
    jobs=[(row,dest,sig) for row in use.to_dict("records")]
    start=monotonic()
    hashes={};results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j,(key,h,u) in enumerate(pool.map(load,jobs),1):
            hashes[key]=h
            results.append(u)
            if j==1 or j%20==0 or j==len(jobs):
                print("CONFIRMED",j,len(jobs),round(monotonic()-start,1),flush=True)
    a={k:(np.concatenate if k=="X" else np.stack)([v[k] for v in results]) for k in results[0]}
    print("AUDIT",a["X"].shape,a["changed"].sum(),a["overflow"].sum(0),a["repairs"].sum(),
          a["qc"][:,2].sum(),flush=True)
    if args.smoke:return
    cov=verify(d,a,masks)
    np.savez(folder/"pack.npz",**a,ids=d.id.to_numpy(str),ch=CH,names=NAMES,arms=CELLS,banks=WAVES)
    as_json(folder/"hashes.json",hashes)
    cov.to_csv(folder/"coverage.csv",index=False)
    as_json(folder/"sealed.json",dict(sig=sig,spec=spec,files={k:sha(folder/k) for k in
            ("pack.npz","hashes.json","coverage.csv")}))
    print("SEALED",len(d),int(a["keep"].sum()),int(cov.blank.sum()),flush=True)


if __name__=="__main__":
    p=parser()
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
