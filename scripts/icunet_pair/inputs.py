"""Rebuild the two pinned metadata files from the local matched MDD cohorts. No scores used."""
from __future__ import annotations
import argparse
import csv
import hashlib
from io import StringIO
from pathlib import Path

from .protocol import PINS,require,sha


def build(local,data,dest):
    sources={"ec":("MDD_EC/Control/raw","MDD_EC/MDD/Raw"),
             "eo":("MDD_EO_processed/HEALTHY/raw","MDD_EO_processed/MDD/raw")}
    stream=StringIO(newline="")
    writer=csv.writer(stream)
    writer.writerow(["pid","session","diagnosis","state","fold","n","file","sha"])
    n=0
    for state,folders in sources.items():
        cohort={}
        for split in ("validation_oof","holdout"):
            path=local/f"results/mdd_{state}_cv/summary/xgboost_raw_{split}.csv"
            with path.open(newline="") as f:
                for r in csv.DictReader(f):
                    sid=r["participant_id"]
                    require(sid not in cohort,"Duplicate split")
                    cohort[sid]=(int(r["true_label"]),int(r.get("fold") or 0),int(r["n_epochs"]))
        for label,sub in enumerate(folders):
            for p in sorted((data/sub).glob("*.edf")):
                pid,ses,task,_=p.stem.split("_")
                y,fold,visits=cohort[pid]
                require(y==label and task=="task-rest"+state.upper(),"Cohort mismatch")
                writer.writerow([pid,ses,label,state,fold,visits,p.name,sha(p)])
                n+=1
    require(n==1064,"Missing expected EEG input")
    items={"inputs/expected.csv":stream.getvalue().encode("utf-8"),
           "inputs/splits.csv":(local/"results/mdd_ec_cv/splits.csv").read_bytes()}
    for file,raw in items.items():
        require(hashlib.sha256(raw).hexdigest()==PINS[file],"Inputs changed "+file)
        p=dest/file
        if p.exists():
            require(sha(p)==PINS[file],"Refuse to overwrite "+str(p))
            continue
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open("xb") as f:
            f.write(raw)
    print("Verified",n,"source files and both assigned groups")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--local",type=Path,default=Path.cwd())
    cli.add_argument("--data",type=Path,default=Path.home()/"Data")
    cli.add_argument("--root",type=Path,required=True)
    args=cli.parse_args()
    build(args.local,args.data,args.root)
