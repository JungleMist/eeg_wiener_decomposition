"""Prepare a row-indexed, identifier-free design for the 4 s sensitivity experiment."""
from __future__ import annotations
import json,hashlib
import pandas as pd
import numpy as np
from scripts.icunet_pair.protocol import require,sha,as_json
from .inventory import parser
from .historical import source
from .scope import verify_config
from .conditional import check


def digest(s):
    return hashlib.sha256("\n".join(map(str,s)).encode()).hexdigest()


def run(args):
    df=source(args)
    root=args.out/"private"
    h=check(args.out/"dependents")
    d=check(args.out/"scope")
    require(h["mask_sha"]==sha(root/"mask_audit.csv"),"Mask source drift")
    mask=pd.read_csv(root/"mask_audit.csv",dtype={"windows":str}).query("method=='classifier' and in_5fold")
    old=args.out.parent/"tdbrain_ec_ecmad_classifier"
    cfg=json.loads((old/"run_config.json").read_text())
    verify_config(cfg)
    require(d["selected"]=="ecmad_g0.02_coherent","Historical selection drift")
    split=pd.read_csv(old/"splits.csv")
    require(split.groupby("participant_id").label.nunique().max()==1 and
            split.groupby("participant_id").fold.nunique().eq(5).all(),"Unverified historical folds")
    role=split.pivot(index="participant_id",columns="fold",values="split")
    test=(role=="test").all(axis=1)
    valid=role=="validation"
    require((test|((valid.sum(1)==1)&((role=="train").sum(1)==4))).all(),"Subject leakage")
    idx=valid.idxmax(axis=1).mask(test,0)
    data=df.loc[df.state=="ec"].sort_values(["pid","session"]).reset_index(drop=True)
    require(data.pid.map(split.drop_duplicates("participant_id").set_index("participant_id").label).eq(
            data.diagnosis).all() and data.pid.map(idx).eq(0).eq(data.fold==0).all(),"Wrong subject")
    archive=pd.read_csv(root/"archive.csv").query("state=='ec' and phase=='g0.02'").set_index("id")
    actual=data[data.id.isin(mask.id)].copy()
    actual["cv"]=actual.pid.map(idx)
    actual["accept"]=actual.id.map(mask.set_index("id").windows)
    actual["spacing"]=actual.id.map(archive.coh_lsb)
    require(len(actual)==529 and actual.pid.nunique()==488 and actual.cv.eq(0).sum()>98
            and actual.accept.str[:24].str.count("1").min()>=5 and not actual.isnull().cv.any(),
            "Insufficient early data")
    early=actual.query("cv>0").groupby("pid").agg(dict(spacing="mean",jump_s="mean"))
    med=early.groupby(early.jump_s<120.1).spacing.median()
    jobs=[]
    for i,r in actual.iterrows():
        a=archive.loc[r.id]
        jobs.append([i,int(r.cv),r["accept"],a.meta_sha,a.spec_sha,a.coh_sha])
    f=root/"mask_plan.json"
    as_json(f,dict(jobs=jobs,order=digest(data.id),source=digest(data.sha),
        masked_sha=sha(root/"mask_audit.csv"),target=sha(old/"run_config.json"),
        split=sha(old/"splits.csv"),median=[med[False],med[True]],settings=cfg["xgboost"],
        preflight=sha(root/"preflight.csv"),code=sha(__file__)))
    print("DESIGN",len(jobs),actual.cv.value_counts().to_dict(),list(med),sha(f))


if __name__=="__main__":
    run(parser().parse_args())
