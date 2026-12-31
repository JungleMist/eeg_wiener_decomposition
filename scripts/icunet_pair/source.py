"""Read-only audit of the paired inputs. Does not use any historical prediction scores."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd

from .protocol import (
    CH, AUX, ALL, BANKS, DUR, GROUPS, TEMPLATE, NAMES, PAIRS, PHASES,
    PINS, ECMAD, SOURCE, as_json, cohort, group_check, map_channels, order_check, require, sha,
)

EXTRA = ("Oz", "P7", "P8", "FCz")


def load_eeg(rec, verify=True):
    import mne
    p=Path(rec["path"])
    if verify:
        require(sha(p)==rec["sha"], f"{p.name}: input hash differs from local")
    with mne.io.read_raw_edf(p, preload=False,verbose="ERROR") as r:
        src=r.ch_names
        idx=map_channels(src, CH+EXTRA)
        require(len(src)==(32 if rec["state"]=="ec" else 26), f"{p.name}: channel count changed")
        if rec["state"]=="ec":
            idx+=map_channels(src, AUX)
        require(r.info["sfreq"]==250 and r.n_times in (30000,30250), f"{p.name}: incompatible time axis")
        require(len(src)==len(set(x.casefold() for x in src)),f"{p.name}: duplicate channels")
        signals=r.get_data(picks=idx,stop=250*DUR)*1e6
        require(signals.shape==(len(idx),250*DUR) and np.isfinite(signals).all(), f"{p.name}: invalid EEG")
        return signals,src,idx,r.n_times


def audit_one(rec):
    x,src,idx,n=load_eeg(rec)
    mapped=[src[i] for i in idx[:22]]
    order_check([s.lower() for s in mapped],[s.lower() for s in CH])
    check=group_check()
    y=x[:22].reshape(22,30,-1)
    flats=np.ptp(y,axis=-1)==0
    row=dict(id=rec["id"],n_times=n,source_channels=" ".join(src),
             raw_indices=" ".join(map(str,idx[:22])),raw_order=" ".join(mapped),
             actual=22,missing=0,groups=check["resolved"],planned=check["planned"],
             targets=check["targets"],min_channels=int((~flats).sum(0).min()),
             n_flat=int(flats.sum()),constant_nonzero=int((flats&(y[:,:,0]!=0)).sum()),
             oz_valid=int(np.ptp(x[len(CH)])>0),aux_count=int(x.shape[0]-26),
             peak_uv=np.abs(y).max(),over200=int((np.abs(y).max((0,2))>200).sum()),
             **{"n_"+name:int((~flats)[i].sum()) for i,name in enumerate(CH)})
    require(row["oz_valid"] and not flats.all(axis=1).any(),
            f"{rec['id']}: entire channel flat (including check electrode)")
    return row


def demographics(pairs, data):
    import openpyxl
    file=data/"TDbrain_EC/TDBRAIN_participants_V3.1.xlsx"
    w=openpyxl.load_workbook(file,read_only=True,data_only=True)
    rows=w.active.iter_rows(max_col=14,values_only=True)
    hdr=list(next(rows))
    lookup={}
    for row in rows:
        item=dict(zip(hdr,row))
        key=(item["TDBRAIN_ID"],"ses-"+str(item["sessID"]))
        require(key not in lookup,"Duplicate demographics")
        lookup[key]=item
    w.close()
    out=[]
    for r in pairs.itertuples():
        m=lookup.get((r.pid,r.session),{})
        out.append([m.get(k) for k in ("age","gender","DISC/REP","indication")])
    pairs[["age","gender","sample","indication"]]=pd.DataFrame(out)
    for k in ["age","gender"]:
        pairs[k]=pd.to_numeric(pairs[k], errors="coerce")
    return sha(file)


def ensure_cpu():
    import os
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","Set CUDA_VISIBLE_DEVICES to the empty string")
    require(all(os.environ.get(k)=="1" for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS")),
            "Limit native parallelism before launching workers")


def positions():
    import mne
    pos=mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    return {name:[CH[i] for i in np.argsort([np.linalg.norm(pos[ch]-pos[name]) for ch in CH])[:4]]
            for name in TEMPLATE if name not in CH}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,default=Path.cwd())
    a.add_argument("--data",type=Path,default=Path.home()/"Data")
    a.add_argument("--workers",type=int,default=6)
    args=a.parse_args()
    ensure_cpu()
    d=args.root/"outputs/audit"
    d.mkdir(parents=True,exist_ok=True)
    all_rows,pairs=cohort(args.root,args.data)
    g=group_check()
    require(len(set(NAMES))==333,"Feature contract changed")
    mapping=positions()
    require(len(mapping)==8 and all(set(v)<=set(CH) for v in mapping.values()),"Template error")
    print("SOURCE",len(all_rows),len(pairs),g, mapping,flush=True)
    metadata=demographics(pairs,args.data)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows=list(ex.map(audit_one,all_rows.to_dict("records"),chunksize=4))
    audit=pd.DataFrame(rows).merge(all_rows.drop(columns="path"),on="id",validate="one_to_one")
    audit.to_csv(d/"source.csv",index=False)
    paired=audit[audit.paired]
    pairs.to_csv(d/"pairs.csv",index=False)
    info={"version":"20261227", "edfs":len(all_rows),"pairs":len(pairs)//2,
          "subjects":pairs.pid.nunique(),"holdout":pairs[pairs.fold==0].pid.nunique(),
          "diagnoses":pairs.drop_duplicates("pid").diagnosis.value_counts().to_dict(),
          "groups":g,"channels":CH,"aux_ec":AUX,"excluded_from_models":EXTRA,
          "template":TEMPLATE,"interpolation":mapping,"phases":PHASES,"ecmad":ECMAD,
          "features":NAMES,"symmetric_pairs":PAIRS,"banks":BANKS,"all":ALL,
          "versions":{k:version(k) for k in ("numpy","scipy","mne","torch","xgboost","shap","pandas","scikit-learn")},
          "pins":PINS, "metadata_sha":metadata, "ic_revision":SOURCE,
          "source_sha":sha(d/"source.csv"),"pairs_sha":sha(d/"pairs.csv"),
          "raw_flat":int(paired.n_flat.sum()), "raw_min":int(paired.min_channels.min()),
          "metadata_missing":int(pairs.age.isna().sum()),"n_4s":len(pairs)*30,
          "over200":int(paired.over200.sum()),"source_layouts":dict(Counter(paired.raw_order))}
    print({k:v for k,v in info.items() if k in ("pairs","subjects","holdout","diagnoses","raw_flat","raw_min",
          "source_layouts","metadata_missing","over200","n_4s")},flush=True)
    if info["raw_flat"]:
        print(paired.loc[paired.n_flat>0,["id","n_flat","constant_nonzero"]].head(6),flush=True)
    as_json(d/"manifest.json",info)


if __name__=="__main__":
    main()
