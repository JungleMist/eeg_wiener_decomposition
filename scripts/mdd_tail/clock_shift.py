"""Within-signal manipulation of the estimated terminal event time on the paired holdout.

The same 121 s counterfactual support and inferred multichannel offset are used
in both arms. Only the event time varies. Each model receives the first 120 s.
No classifier is fitted and no source file is written.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from time import monotonic
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,NAMES,as_json,group_check,map_channels,require,order_check,sha
from scripts.icunet_pair.design import PRIMARY
from scripts.icunet_pair.source import load_eeg
from . import native,steps,engine,paired
from .inventory import parser

# Descriptive medians selected after seeing the two acquisition regimes.
CLOCK={"early":120.016,"late":120.578}
FS=steps.FS


def shifted(source,fields,dc):
    require(steps.fit_criteria(fields) and source.shape[0]==23 and source.shape[1] in (30000,30250),
            "Counterfactual requires all 23 electrodes and a supported response")
    base=steps.remove(source,fields,dc)[:,:120*FS]
    y=steps.fit_all_channels(source,fields,dc)
    coeff=y[:,abs(dc).argmax()]/dc[abs(dc).argmax()]
    require(np.allclose(y,coeff[:,None]*dc,atol=1e-9),"Step amplitude drift")
    signals={}
    for tag,t in CLOCK.items():
        lag=int(round((121.-t)*steps.F0))
        a=base.copy()
        template=steps.library()[lag-1,:7*FS]
        a[:,113*FS:]+=coeff[:,None]*template
        native.waveform(a[:22],FS,CH)
        if source.shape[1]==121*FS and fields["lag_500"]==lag:
            require(abs(a-source[:,:120*FS]).max()<1e-7,"Reinsertion failed")
        signals[tag]=a
    require(np.array_equal(signals["early"][:,:113*FS],signals["late"][:,:113*FS])
            and np.array_equal(base[:,:112*FS],source[:,:112*FS]),"Background modified")
    return signals


def inputs(args):
    require(args.server,"Inference is restricted to the CPU server")
    df,a,ctx=paired.references(args)
    hold=df[df.fold==0].reset_index(drop=True)
    times=ctx.pop("times").set_index("id").loc[hold.id]
    require(len(hold)==212 and hold.pid.nunique()==98 and times.strong.all(),"Unexpected test subset")
    ctx["times"]=times
    ctx["change"]=dict(script=sha(__file__),baseline=ctx["run"],clock=CLOCK,
                         selected=hashlib.sha256("\n".join(hold.id).encode()).hexdigest(),
                         configuration=group_check())
    ctx["hash"]=hashlib.sha256(json.dumps(ctx["change"],sort_keys=True).encode()).hexdigest()
    return df,a,hold,ctx


def work(job):
    rec,folder=job
    uid=rec["id"];ctx=paired.JOINED
    file=folder/(uid+".npz")
    receipt=folder/(uid+".json")
    if not receipt.is_file():
        r=native.read(rec["path"],state=rec["state"],expect=rec["sha"])
        native.source_check(r)
        source=r.signals[map_channels(r.names,CH+("Oz",))]
        original=load_eeg(rec)[0][:23]
        require(abs(source[:,:30000]-original).max()<1.e-6,"EEG order changed")
        source[:,:30000]=original
        fields,_,dc,_=steps.locked_fit(r.x)
        require(fields["lag_500"]==ctx["times"].at[uid,"lag_500"],"Clock mismatch")
        samples=shifted(source,fields,dc)
        v=dict(id=uid,source=r.sha,contract=ctx["hash"])
        for tag,z in samples.items():
            sub=engine.pipeline(z,ctx["net"],ctx["mapping"])
            v.update({tag+"_"+k:x for k,x in sub.items()})
        pending=file.with_suffix(".work.npz")
        np.savez(pending,**v)
        pending.replace(file)
        as_json(receipt,dict(sig=ctx["hash"],sha=sha(file)))
    q=json.loads(receipt.read_text())
    require(q["sig"]==ctx["hash"] and q["sha"]==sha(file),"Damaged counterfactual cache")
    features={};gates=[];retry=[]
    with np.load(file,allow_pickle=False) as f:
        require(str(f["contract"])==ctx["hash"] and str(f["source"])==rec["sha"] and
                str(f["id"])==uid,"Wrong input for clock shift")
        for tag in CLOCK:
            bank={k[len(tag)+1:]:f[k] for k in f.files if k.startswith(tag+"_")}
            flat,err=engine.validate(bank)
            d=bank["diag"]
            gates.append(dict(id=uid,state=rec["state"],arm=tag,groups=len(d)*4,expected=52,
                processed=int((d[:,:,1]==0).sum()),below=int((d[:,:,1]==1).sum()),
                retries=len(bank["retries"]),error=err))
            for w,c,h,u,b,l in bank["retries"]:
                retry.append((uid,tag,w,CH[int(c)],h,u,b,l))
            X,occ,oz=paired.describe(bank["signals"],bank["oz"])
            features.update({tag+"_X":X,tag+"_occ":occ,tag+"_oz":oz,tag+"_flat":flat})
    return features,gates,retry,q["sha"]


def checked(args):
    df,a,hold,ctx=inputs(args)
    root=args.out/"private/clock"
    receipt=json.loads((root/"complete.json").read_text())
    require(receipt["source"]==ctx["change"] and receipt["sig"]==ctx["hash"] and
            all(sha(root/k)==h for k,h in receipt["files"].items()),"Unsealed clock shift")
    with np.load(root/"features.npz",allow_pickle=False) as z:
        order_check(z["ch"]);order_check(z["banks"],PRIMARY);order_check(z["names"],NAMES)
        require(np.array_equal(z["ids"],hold.id),"Mismatched clock arms")
        out={k:z[k] for k in z.files}
    for tag in CLOCK:
        require(np.isfinite(out[tag+"_X"]).all() and out[tag+"_X"].shape==(212,5,333) and
                out[tag+"_flat"].shape==(212,5,22,30) and (~out[tag+"_flat"]).any((2,3)).all(),
                "Changed branch data")
    return df,a,hold,out,receipt


def run(args):
    _,_,hold,ctx=inputs(args)
    base=args.out/"private/clock"
    folder=base/ctx["hash"]
    folder.mkdir(parents=True,exist_ok=True)
    selection=hold.groupby(["state","diagnosis"]).head(1) if args.smoke else hold
    jobs=[(r,folder) for r in selection.to_dict("records")]
    start=monotonic()
    data=[];gates=[];retries=[];hashes={}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=paired.init,initargs=(args.prior,ctx)) as pool:
        for i,(out,rows,retry,h) in enumerate(pool.map(work,jobs)):
            data.append(out);gates.extend(rows);retries.extend(retry);hashes[jobs[i][0]["id"]]=h
            if i==0 or (i+1)%20==0 or i+1==len(jobs):
                print("VERIFIED",i+1,len(jobs),len(retries),round(monotonic()-start,2),flush=True)
    if args.smoke:
        return
    pack={k:np.stack([v[k] for v in data]) for k in data[0]}
    cov=[r for tag in CLOCK for r in paired.coverage(hold,tag,pack[tag+"_flat"])]
    pd.DataFrame(cov).to_csv(base/"coverage.csv",index=False)
    pd.DataFrame(gates).to_csv(base/"gates.csv",index=False)
    pd.DataFrame(retries,columns=["id","tag","window","channel","hz","before","loading","after"]).to_csv(
            base/"retries.csv",index=False)
    np.savez(base/"features.npz",**pack,ids=hold.id.to_numpy(str),names=NAMES,banks=PRIMARY,ch=CH)
    as_json(base/"waves.json",hashes)
    as_json(base/"complete.json",dict(source=ctx["change"],sig=ctx["hash"],files={k:sha(base/k) for k in
          ["waves.json","coverage.csv","gates.csv","retries.csv","features.npz"]}))
    checked(args)
    print("COMPLETE",len(data),len(gates),len(retries))


if __name__=="__main__":
    p=parser()
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
