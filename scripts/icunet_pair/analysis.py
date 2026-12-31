"""Audited analysis of the paired IC-U-Net / ECMAD experiment. No training occurs here."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time
import json
import shutil

import numpy as np
import pandas as pd

from .periods import read_corrected
from .design import TASKS,DETAILED
from .protocol import sha,require,as_json
from .quality import check_quality
from .study import Population,write_tables
from .train import digest,check_stage,completed,path
from .sensitivity import setup,first_plan
from . import strict,compare_extraction
from .outcomes import main_effects,primary,permutation,strata,evaluate,compare
from .physiology import direct,masks_for


def verify_first(root,df,a,pack):
    folder,contract,rows,arr,select=setup(root,df,a,pack)
    receipt=json.loads((folder/"first.json").read_text())
    require(receipt["contract"]==contract and receipt["fits"]==len(first_plan())
            and receipt["metadata"]==sha(folder/"metadata.csv")
            and receipt["predictions"]==sha(folder/"metadata_predictions.csv"),"Bad sensitivity stage")
    for key in first_plan():
        r=completed(path(folder,key),contract)
        require(r and r["job"]==list(key),"Missing first refit")
    return rows,folder,receipt


def run(args):
    started=time.monotonic()
    root=args.root
    out=root/"outputs"
    qc=check_quality(root,True)
    df,a,pack=read_corrected(root)
    require(qc["pack_sha"]==pack,"Changed frozen pack")
    folder=out/"models"
    dest=out/("interim" if args.before_null else "summary")
    dest.mkdir(exist_ok=True)
    contract=digest(pack)
    counts={k:check_stage(folder,k,contract) for k in (["dev","test"] if args.before_null
                                                     else ["dev","test","null"])}
    first_df,first_folder,counts["first"]=verify_first(root,df,a,pack)
    checked=json.loads((out/"strict/strict.json").read_text())
    require(checked["contract"]==dict(**contract,subset="no_retry_g01",script=sha(strict.__file__),
            audit=qc["repair_sha"]) and checked["fits"]==21 and checked["max_error"]<1e-4
            and checked["table"]==sha(out/"strict/strict.csv"),"Invalid retry-free analysis")
    counts["strict"]=checked
    tables=defaultdict(list)
    dev=Population(df,"dev")
    test=Population(df,"test")
    require(set(dev.ids).isdisjoint(test.ids),"Partition overlap")
    private=out/"paired_results"
    private.mkdir(exist_ok=True)
    for pop in (dev,test):
        print("SIGNAL",pop.split,pop.n,flush=True)
        signal=direct(pop,a,tables)
        masks,cutoff=masks_for(root,df,a,pop,dev)
        models=main_effects(pop,df,folder,signal,tables)
        primary(pop,signal,models,tables)
        strata(pop,masks,cutoff,signal,models,tables)
        one=Population(first_df,pop.split)
        require(np.array_equal(one.ids,pop.ids) and np.array_equal(one.y,pop.y),"Unequal sensitivity groups")
        for t in TASKS:
            for c in DETAILED:
                r=evaluate(one,first_df,first_folder,t,c,signal,tables,set_name="first")
                compare(pop,t,c,"first_visit",models[t][c],r,"vs_first",tables)
        values=dict(pid=pop.ids,y=pop.y,fold=pop.fold,db=signal["db"],oz=signal["oz"],
                    linear=signal["linear"],eog=signal["eog"],age=signal["age"],sex=signal["sex"])
        for t,group in models.items():
            for c,arr in group.items():
                for name in ("p","signed","loss","post","first_mass","total_mass","bank_delta"):
                    values["_".join([t,c,name])]=arr[name]
        np.savez_compressed(private/(pop.split+".npz"),**values)
        if pop.split=="test" and not args.before_null:
            permutation(pop,df,folder,models,tables)
    write_tables(dest,tables)
    for f in ("coverage.csv","groups.csv","numeric.csv","quality.json"):
        shutil.copyfile(out/"quality"/f,dest/f)
    for f in ("manifest.json","export.json","parity.json","numerical_test.json"):
        shutil.copyfile(out/"audit"/f,dest/f)
    shutil.copyfile(out/"first"/"metadata.csv",dest/"metadata.csv")
    shutil.copyfile(out/"strict/strict.csv",dest/"strict.csv")
    shutil.copyfile(out/"physiology/periods.json",dest/"periods.json")
    if not args.before_null:
        replay=json.loads((out/"physiology/replay.json").read_text())
        original=json.loads((dest/"periods.json").read_text())
        verified_code=(replay["code"]==original["code"] or
                       (replay.get("variant")=="full_second_extraction" and
                        replay["code"]==sha(compare_extraction.__file__) and
                        replay["independent_code"]==original["code"]))
        require(replay["pack"]==pack and replay["rows"]==len(df)
                and replay["predictors"]==original["predictors"] and verified_code,
                "Predictor replay failed")
        shutil.copyfile(out/"physiology/replay.json",dest/"replay.json")
    summary=dict(pack=pack,stages=counts,elapsed=time.monotonic()-started,
        n_fits=sum(z["fits"]+z.get("metadata_fits",0) for z in counts.values()),
        n_permutations=0 if args.before_null else 199,
        tables={k:len(v) for k,v in tables.items()},
        sources={p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        files={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file() and
               p.name!="complete.json" and p.suffix in (".csv",".json")})
    as_json(dest/"complete.json",summary)
    print("SEALED",dest,summary["n_fits"],summary["tables"],round(summary["elapsed"],1),flush=True)
    print(pd.DataFrame(tables["primary"]).query("split=='test'").to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--before-null",action="store_true")
    run(cli.parse_args())
