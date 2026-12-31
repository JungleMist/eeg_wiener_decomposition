"""Full source validation prior to any modelling or waveform fitting."""
from __future__ import annotations
import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from scripts.icunet_pair.protocol import (CH,DIRS,PINS,as_json,group_check,require,sha)
from scripts.icunet_pair.source import ensure_cpu
from .native import read,source_check

LOCAL=dict(DIRS)
LOCAL.update({("ec",0):"MDD_EC/Control/raw",("ec",1):"MDD_EC/MDD/Raw"})
DEFAULT=Path("results/mdd_tail_origin_20261227")


def files(args):
    data=args.data
    src=args.prior
    dirs=DIRS if args.server else LOCAL
    for p,h in PINS.items():
        if p.startswith("inputs/"):
            require(sha(src/p)==h,f"Changed historical manifest {p}")
    m=pd.read_csv(src/"inputs/expected.csv")
    require(len(m)==1064 and m.pid.nunique()==493 and not m.duplicated(["pid","session","state"]).any()
            and m.groupby("pid").fold.nunique().eq(1).all() and m.groupby("pid").diagnosis.nunique().eq(1).all(),
            "Mismatch in participant manifest")
    m["pair"]=m.pid+"_"+m.session
    m["id"]=m.pair+"_"+m.state
    m["paired"]=m.duplicated("pair",keep=False)
    require(m.paired.sum()==1060 and m[m.paired].pid.nunique()==489,"Mismatch in pair manifest")
    m["path"]=[str(data/dirs[r.state,r.diagnosis]/r.file) for r in m.itertuples()]
    for d in dirs.values():
        require({str(p) for p in (data/d).glob("*.edf")}=={p for p in m.path if Path(p).parent==data/d},
                f"Directory drift {d}")
    bdfs=sorted((data/("TDbrain_EC/" if args.server else "")/"Non-MDD_EC/raw").glob("*.bdf"))
    bdf=[]
    for p in bdfs:
        match=re.fullmatch(r"(sub-\d+)_(ses-\d+)_task-restEC_raw.bdf",p.name)
        require(match is not None,"Unknown control recording")
        pid,ses=match.groups()
        bdf.append(dict(pid=pid,session=ses,id=p.stem,state="ec",path=str(p),sha=None))
    require(len(bdf)==601 and len({r["id"] for r in bdf})==len(bdf),"Control inventory changed")
    require(not set(m.pid).intersection(r["pid"] for r in bdf),"Matched control exists, revisit design")
    return m,bdf


def check(row):
    r=read(row["path"],state=row["state"],expect=row["sha"])
    return dict(id=row["id"],pid=row["pid"],session=row["session"],state=row["state"],
                diagnosis=row.get("diagnosis"),fold=row.get("fold"),paired=row.get("paired"),
                source="bdf" if r.bdf else "edf",**source_check(r))


def run(args):
    ensure_cpu()
    out=args.out/"private"
    out.mkdir(parents=True,exist_ok=True)
    m,b=files(args)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        table=pd.DataFrame(pool.map(check,m.to_dict("records")+b,chunksize=6))
    # Two historical EC visits duplicate the same person's earlier EC file.
    # Never pool participants or allow a content duplicate across folds.
    dup=table[table.duplicated("sha",keep=False)]
    require(table.id.is_unique and table.groupby("sha").pid.nunique().eq(1).all()
            and len(dup[dup.source=="edf"])==4 and dup.state.eq("ec").all()
            and dup.groupby("sha").fold.nunique().le(1).all(),"Unexpected duplicate sources")
    table["duplicate_file"]=table.duplicated("sha",keep=False)
    table.to_csv(out/"preflight.csv",index=False)
    report={"layout":CH,"gate_configuration":group_check(),"sha_manifest":sha(out/"preflight.csv"),
            "source_count":len(m),"pairs":int(m.paired.sum()//2),"nonoverlap_bdf":len(b),
            "match_bdf_pids":0,"n_control_people":len({r["pid"] for r in b}),
            "duplicate_rows":len(dup),"details":{}}
    for (source,state),df in table.groupby(["source","state"]):
        report["details"][source+"_"+state]=dict(n=len(df),n_unique=df.pid.nunique(),
                valid=int(df.valid.sum()),total=int(df.total.sum()),flat_channel=int(df.whole_flat.sum()),
                min_nonflat=int(df.min_nonflat.min()),max_mne_error_uv=float(df.mne_max_error_uv.max()),
                durations={str(k):int(v) for k,v in df.seconds.value_counts().items()})
    as_json(args.out/"preflight.json",report)
    print(report["details"])


def checked_files(args):
    import json
    rows,bdf=files(args)
    file=args.out/"private"/"preflight.csv"
    q=json.loads((args.out/"preflight.json").read_text())
    require(q["sha_manifest"]==sha(file) and q["gate_configuration"]==group_check() and
            tuple(q["layout"])==CH,"Changed input validation")
    m=pd.read_csv(file).set_index("id")
    require(set(rows.id)|{r["id"] for r in bdf}==set(m.index),"Inventory drift")
    require((m.loc[rows.id,"sha"].values==rows.sha.values).all(),"Unexpected source hash")
    for r in bdf:
        r["sha"]=m.loc[r["id"],"sha"]
    return rows,bdf


def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path.home()/"Data")
    p.add_argument("--prior",type=Path,default=Path("results/icunet_pair_cpu_20261227"))
    p.add_argument("--server",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--out",type=Path,default=DEFAULT)
    return p


if __name__=="__main__":
    run(parser().parse_args())
