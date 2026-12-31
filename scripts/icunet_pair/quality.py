"""Enforce preparation, separation and layout integrity before fit, summary or resume."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np

from .protocol import (ALL,BANKS,CH,NAMES,PHASES,OK,BELOW,as_json,order_check,
                       group_check,require,sha)
from .features import read_pack
from .separate import check_audit
from .study import read_formats,write_tables
from .design import COLUMNS,CONDITIONS,parts,names_for,fold_indices


def coverage_rows(df,types,status):
    rows=[]
    gates=[]
    for split,flag in [("all",np.ones(len(df),bool)),("dev",df.fold.gt(0)),("test",df.fold.eq(0))]+[
            ("fold"+str(f),df.fold.eq(f)) for f in range(1,11)]:
        for state in ("all","ec","eo"):
            sub=np.where(flag if state=="all" else flag&df.state.eq(state))[0]
            n=len(sub)
            people=df.pid[sub].nunique()
            for b,bank in enumerate(ALL):
                t=types[sub,b]
                use=(t==0)
                total=use.sum(1)
                counts=use.sum((0,2))
                flat=~use.any((1,2))
                rows.append(dict(split=split,state=state,bank=bank,participants=people,
                    records=n,windows=30*n,actual=22,model=22,missing=0,passthrough=0,
                    nonflat=use.sum(),expected=use.size,zero=(t==1).sum(),constant=(t==2).sum(),
                    fully_flat_records=flat.sum(),subjects_affected=df.pid[sub[flat]].nunique(),
                    worst_window=total.min(),complete_windows=(total==22).sum(),
                    min_per_channel=counts.min(),**dict(zip(CH,counts))))
            for k,p in enumerate(PHASES):
                st=status[sub,k]
                gates.append(dict(split=split,state=state,phase=p,targets_per_window=22,
                    groups=len(sub)*13*4,planned=len(sub)*13*4,targets=st.size,expected=n*13*22,
                    processed=(st==OK).sum(),below=(st==BELOW).sum(),unknown=(~np.isin(st,[OK,BELOW])).sum()))
    return pd.DataFrame(rows),pd.DataFrame(gates)


def check_quality(root,with_pack):
    df,info,digest,obj=check_audit(root)
    out=root/"outputs"
    d=out/"audit"
    read_formats(root,df,digest)
    s=pd.read_csv(d/"source.csv")
    require(s.id.is_unique and s.actual.eq(22).all() and s.targets.eq(22).all() and
            s.missing.eq(0).all() and s.groups.eq(4).all() and s.planned.eq(4).all()
            and s[s.paired].min_channels.eq(22).all() and set(s[s.paired].id)==set(df.id),
            "Invalid source coverage")
    for i in range(11):
        fold_indices(df,i)
    waves=json.loads((d/"waves.json").read_text())
    require(waves["digest"]==digest and set(waves["files"])==set(df.id) and
            waves["groups"]==len(df)*4*13*4 and waves["all_flat"]==0 and
            waves["max_roundtrip_error"]<1e-5 and waves["max_relative_error"]<2e-5 and
            waves["repair_sha"]==sha(d/"waves_ridge.csv"),"Incomplete separation audit")
    with np.load(d/"waves_coverage.npz",allow_pickle=False) as f:
        order_check(f["channels"])
        require(tuple(f["banks"])==ALL and tuple(f["phases"])==tuple(PHASES) and
                np.array_equal(f["ids"],df.id.to_numpy(str)),"Incorrect coverage layout")
        t=f["types"]
        st=f["status"]
    require(t.shape==(len(df),len(ALL),22,30) and np.isin(t,[0,1,2]).all()
            and (t>0).sum()==waves["flat"] and t.size==waves["windows"]
            and (t==0).sum(2).min()==waves["min_nonflat"] and
            st.shape==(len(df),4,13,22) and (st==OK).sum()==waves["processed"] and
            (st==BELOW).sum()==waves["below"] and st.size==waves["candidates"]
            and np.isin(st,[OK,BELOW]).all(), "Invalid coverage receipt")
    z=pd.read_csv(d/"waves_coverage.csv")
    require(len(z)==len(ALL)*len(df) and not z.duplicated(["id","bank"]).any(),"Missing branch")
    for j,b in enumerate(ALL):
        m=z[z.bank==b].set_index("id").loc[df.id]
        require(np.array_equal(m[list(CH)].to_numpy(),(t[:,j]==0).sum(2)) and
                np.all((t[:,j]==0).any((1,2))),"Failed raw/pre-transform flat check "+b)
    require(len(COLUMNS)==333 and tuple(c[0] for c in COLUMNS)==NAMES,"Feature mismatch")
    for c in CONDITIONS:
        require(len(set(names_for(c)))==len(parts(c))*333,"Bad bank mapping "+c)
    cov,groups=coverage_rows(df,t,st)
    retries=pd.read_csv(d/"waves_ridge.csv").merge(df[["id","pid","state","fold"]],on="id",validate="m:1")
    require(len(retries)==waves["adjusted_bins"] and (retries.final_peak<=50).all() and
            np.isin(retries.phase,list(PHASES.values())).all(),"Unresolved frequency instability")
    nums=[]
    for p,v in PHASES.items():
        for split,ind in [("all",df.fold.ge(0)),("dev",df.fold.gt(0)),("test",df.fold.eq(0))]:
            g=retries[retries.phase.eq(v)&retries.id.isin(df.id[ind])]
            nums.append(dict(phase=p,split=split,total_records=ind.sum(),n_persons=df.pid[ind].nunique(),
                       affected_records=g.id.nunique(),affected_persons=g.pid.nunique(),
                       target_windows=len(g[["id","window","ch"]].drop_duplicates()),
                       total_target_windows=int(ind.sum()*13*22),n_bins=len(g),
                       initial_max=g.initial_peak.max(),final_max=g.final_peak.max(),
                       alpha_bins=g.hz.between(8,13).sum(),occipital_bins=g.ch.isin(["O1","O2"]).sum()))
    q=out/"quality"
    write_tables(q,dict(coverage=cov,groups=groups,numeric=nums))
    qc=dict(**{k:v for k,v in waves.items() if k!="files"},channels=CH,features=NAMES,
            pre_gate=group_check(),coverage_sha=sha(q/"coverage.csv"),groups_sha=sha(q/"groups.csv"),
            numeric_sha=sha(q/"numeric.csv"),templates=info["interpolation"],version=info["versions"],
            raw_flat=info["raw_flat"],over200=info["over200"],keys=list(BANKS))
    if with_pack:
        _,a,h=read_pack(root)
        require(np.isfinite(a["absolute"]).all() and (a["absolute"]>=0).all() and
                np.array_equal(a["ids"],df.id.to_numpy(str)) and
                np.isfinite(a["eog"][df.state=="ec"]).all() and np.isnan(a["eog"][df.state=="eo"]).all(),
                "Unusable physiology inputs")
        qc.update(pack_sha=h,nonfinite_features=int((~np.isfinite(a["X"])).sum()),
                  over200_filtered=int((~a["keep"]).sum()),near_flat=int(a["near_flat"].sum()))
    as_json(q/("quality.json" if with_pack else "pre_feature.json"),qc)
    print("QC PASS",len(df),"layouts",len(ALL),waves["groups"],"groups",waves["processed"],
          "processed",waves["below"],"below",waves["flat"],"flat of",waves["windows"],
          "adjusted",len(retries),"roundtrip",waves["max_roundtrip_error"],
          "max_reconstruction",waves["max_relative_error"],"with_pack",with_pack,flush=True)
    print(pd.DataFrame(nums).query("split=='all'").to_string(index=False),flush=True)
    return qc


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--before-features",action="store_true")
    args=cli.parse_args()
    check_quality(args.root,not args.before_features)
