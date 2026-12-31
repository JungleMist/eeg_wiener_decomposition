"""Known-increment gains and features after all perturbations have passed channel checks."""
from __future__ import annotations

import json
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np
import pandas as pd

from . import features
from .design import PRIMARY
from .features import profile
from .protocol import CH, NAMES, order_check,require,sha,as_json
from .probe_signals import (PROBES,POLARITIES,filename,input_refs,read_baseline,read_probe,
                            increment)
from .separate import after,before


def response(changed,base,q,sign):
    """Project channel-by-time responses onto the known filtered increment."""
    require(sign in POLARITIES,"Missing perturbation sign")
    q=sign*q
    energy=np.sum(q*q)
    require(energy>0,"Invalid perturbation")
    delta=changed.astype(float)-base.astype(float)
    gain=np.sum(delta*q,axis=(1,2))/energy
    orth=np.linalg.norm(delta-gain[:,None,None]*q,axis=(1,2))/np.sqrt(energy)
    untouched=(np.ptp(q,axis=-1)==0)
    spread=np.linalg.norm(delta[:,untouched],axis=(1,2))/np.sqrt(energy)
    require(np.allclose([gain[0],gain[1]+gain[2],gain[3]+gain[4]],1.,rtol=0,atol=2e-5),
            "Unbalanced projection of additive branches")
    require(orth[0]<2e-5 and np.all(orth>=0),"Failed raw projection")
    return np.stack([gain,orth,spread],axis=1)


def one(item):
    root,rec,info,digest,stamp,files=item
    dest=root/"outputs/probes"
    base=read_baseline(root,rec,info,digest)
    rows=[]
    for kind in PROBES:
        q=after(before(increment(kind,rec["number"]))).astype(float)
        for sign in POLARITIES:
            file=dest/"waves"/filename(rec,kind,sign)
            require(sha(file)==files[file.name],"Probe hash mismatch")
            x,typ,st,retry,err=read_probe(file,rec,kind,sign,stamp)
            vectors=np.stack([profile(y) for y in x])
            np.testing.assert_allclose(vectors[:,5:198:9],np.var(x.astype(float),axis=-1),
                                       rtol=2e-5,atol=1e-25)
            rows.append((file.name,vectors,response(x,base,q,sign)))
    return rows


def checked(root):
    recs,info,digest,stamp=input_refs(root)
    folder=root/"outputs/probes"
    w=json.loads((folder/"waves.json").read_text())
    require(w["digest"]==stamp and w["count"]==784 and w["subjects"]==98 and
            w["targets"]==w["processed"]+w["below"] and w["min_nonflat"]>0 and w["constant"]==0
            and w["max_error"]<2e-5 and w["max_input_error"]<2e-5 and
            w["numeric"]==sha(folder/"waves_retries.csv") and
            w["coverage"]==sha(folder/"waves_coverage.npz"),"Incomplete probe inputs")
    names=[filename(r,k,s) for r in recs for k in PROBES for s in POLARITIES]
    require(set(w["files"])==set(names),"Missing probe waveforms")
    with np.load(folder/"waves_coverage.npz",allow_pickle=False) as a:
        order_check(a["ch"])
        require(tuple(a["banks"])==PRIMARY and np.array_equal(a["files"],names) and
                a["types"].shape==(784,5,22,30) and (a["types"]==0).any((2,3)).all() and
                a["status"].shape==(784,13,22) and np.isin(a["status"],[0,1]).all(),
                "Invalid cached coverage of perturbation signals")
    return recs,info,digest,stamp,w,names


def main(args):
    t=time.monotonic()
    recs,info,digest,stamp,w,names=checked(args.root)
    folder=args.root/"outputs/probes"
    items=[(args.root,rec,info,digest,stamp,w["files"]) for rec in recs]
    print("PROBE FEATURES",len(recs),args.workers,flush=True)
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,rows in enumerate(pool.map(one,items),1):
            results.extend(rows)
            if i==1 or i%10==0 or i==len(items):
                print("PROJECT",i,len(items),round(time.monotonic()-t,1),flush=True)
    require([z[0] for z in results]==names,"Shuffled increments")
    x=np.stack([r[1] for r in results])
    response_data=np.stack([r[2] for r in results])
    require(np.isfinite(x).all() and np.isfinite(response_data).all(),"Nonfinite control")
    np.savez(folder/"features.tmp.npz",X=x,response=response_data,names=NAMES,
        files=names,ids=[rec["id"] for rec in recs],banks=PRIMARY,channels=CH)
    (folder/"features.tmp.npz").replace(folder/"features.npz")
    receipt=dict(stamp=stamp,sha=sha(folder/"features.npz"),count=len(x),seconds=time.monotonic()-t,
                 source=sha(__file__),extractor=sha(features.__file__),waves=sha(folder/"waves.json"))
    as_json(folder/"features.json",receipt)
    print("SEALED probe features",receipt,flush=True)


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--workers",type=int,default=6)
    args=cli.parse_args()
    with (args.root/"outputs/probes.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
