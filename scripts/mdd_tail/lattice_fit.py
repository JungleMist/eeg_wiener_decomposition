"""CPU classification of the same 96 s data at three component resolutions."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import hashlib
import json
import multiprocessing as mp
from time import monotonic
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,NAMES,sha,as_json,group_check,order_check,require
from scripts.icunet_pair.study import write_tables
from . import lattice,legacy_fit as fit
from .legacy_wave import BANKS,CONDITIONS,PHASES
from .lattice import ARMS
from .inventory import parser

KEYS=[(s,f,arm,k) for s in ("ec","eo") for f in range(1,11) for arm in ARMS for k in CONDITIONS
      if k!="raw" or arm=="precision"]


def preflight(args):
    require(args.server,"Classifiers are restricted to the CPU server")
    df,a,q=lattice.checked(args)
    require(len(df)==1064 and tuple(a["banks"])==BANKS and tuple(a["names"])==NAMES
       and a["X"].shape==(1064,3,9,333) and np.isfinite(a["X"]).all() and
       np.array_equal(a["X"][:,:,0],np.broadcast_to(a["X"][:,0:1,0],(1064,3,333))),
       "Incorrect intervention pack")
    r=pd.read_csv(args.out/"lattice/retries.csv")
    flag=a["diag"][:,:,:,0]
    require(flag.shape==(1064,2,4,10,22) and (flag==1).sum()==(a["diag"][:,:,:,1]<.15).sum()
       and set((df.id[i],u,k,j,c) for i,u,j,k,c in np.argwhere(flag==2))==set(zip(
              r.id,r.intervention,r.epoch,r.phase_index,r.lead_index))
       and (r.before>50).all() and (r.after<=50).all() and (r.loading>1.e-4).all(),
       "Unexplained numerical issue")
    masks=a["flats"]
    changed=masks[:,2]&~masks[:,0]
    # The source stage separately reconstructs each decimation-induced
    # constant from the two alternating codes, before sealing the file.
    for i,j,b,c,w in np.argwhere(changed):
        require(j>0 and b in (2,4,6,8) and 0<w<23 and a["measure"][i,b-1,j-1]>0
                and not masks[i,2,0,b,c,w],"Unverified decimation exception")
    require(np.array_equal(masks[:,0],masks[:,3]|masks[:,4]) and not masks[:,4,0].any()
        and (~masks[:,2]).any((3,4)).all()
        and a["measure"][:,:,9].max()<.5001,"Invalid flat-signal evidence")
    gates=[]
    for (state,fold),part in df.groupby(["state","fold"]):
        for t,variant in enumerate(("original","subtracted")):
            for j,key in enumerate(PHASES):
                z=flag[part.index,t,j]
                require(np.isin(z,[0,1,2]).all() and z.size==len(part)*10*22,"Unverified candidates")
                gates.append(dict(state=state,fold=fold,variant=variant,phase=key,n=len(part),
                    planned=len(part)*10*4,executed=len(part)*10*4,below=(z==1).sum(),processed=(z==0).sum(),
                    retried=(z==2).sum(),candidates=z.size))
    info=dict(source=q["sig"],features=q["files"],code=sha(__file__),fit=sha(fit.__file__),
              groups=group_check(),libraries={k:version(k) for k in ("xgboost","shap","scikit-learn","numpy")})
    sig=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()
    return df,a,info,sig,pd.DataFrame(gates)


def run(args):
    df,a,info,sig,checks=preflight(args)
    root=args.out/"lattice/models"
    root.mkdir(parents=True,exist_ok=True)
    require(len(KEYS)==740,"Missing model")
    selectors={(s,f):fit.selectors(df,s,f) for s in ("ec","eo") for f in range(1,11)}
    fit.DATA.update(root=root,sig=sig,df=df,selectors=selectors,
                arrays={k+"_X":a["X"][:,j] for j,k in enumerate(ARMS)})
    checks.to_csv(root/"gates.csv",index=False)
    print("PREFLIGHT",len(df),checks.executed.sum(),sig,flush=True)
    start=monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork"),
                             initializer=fit.initialize) as pool:
        for i,d in enumerate(pool.map(fit.fit_one,KEYS)):
            if i%50==0 or i+1==len(KEYS):
                print("FITS",i+1,len(KEYS),round(monotonic()-start,1),flush=True)
    receipts=[fit.recover(root,k,sig) for k in KEYS]
    as_json(root/"seal.json",dict(sig=sig,contract=info,checks=receipts,audit=sha(root/"gates.csv")))
    print("COMPLETE",len(receipts),max(d["max_error"] for d in receipts))


if __name__=="__main__":
    run(parser().parse_args())
