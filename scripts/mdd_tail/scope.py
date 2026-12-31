"""Scope check for the archived 4-second, fusion and cross-dataset experiments.

The only prediction data here are previously saved probabilities. No source
or transfer model is trained or loaded. Do not import joblib artifacts.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scripts.icunet_pair.protocol import CH,PAIRS,require,order_check,group_check,as_json,sha
from scripts.icunet_pair.study import write_tables
from .inventory import parser
from .historical import source
from .conditional import check,table,diagnosis,wins,boot_ci

SELECT="ecmad_g0.02_coherent"


def verify_config(c):
    order_check(c["channels"],CH)
    require(tuple(map(tuple,c["symmetric_pairs"]))==PAIRS and c["xgboost"]["device"]=="cpu" and
            c["xgboost"]["n_estimators"]==300 and
            ["-".join(g) for g in c["channel_groups"]]==list(group_check()["groups"]),
            "Wrong configuration")


def transfer(base,get,trained):
    folder=base/"mdd_to_ds003478_transfer"
    params=get(folder/"models/metadata.json")
    verify_config(params)
    require(params["training"]==trained and params["ecmad"]["selected_candidate"]==SELECT
            and params["features"]["ecmad"]==333,"Transfer source cohort changed")
    data=get(folder/"predictions/subject_predictions.csv",
             usecols=["participant_id","label","included","raw","ecmad"])
    sel=data[data.included==True].copy()
    require(sel.participant_id.is_unique and len(sel)==106 and sel.label.sum()==30 and
            set(sel.label)=={0,1},"Unexpected target labels")
    summary=get(folder/"summary/transfer_metrics.csv").query("threshold_type=='MDD-frozen'").set_index("method")
    table=[]
    matrices={}
    for k in ("raw","ecmad"):
        y=sel.label.to_numpy().astype(bool)
        p=sel[k].to_numpy()
        matrix=wins(p[y],p[~y])
        threshold=params["thresholds"][k]
        accuracy=np.mean((p>=threshold)==y)
        archive=summary.loc[k]
        require(abs(archive.auroc-matrix.mean())<1e-10 and abs(archive.threshold-threshold)<1e-10 and
                abs(archive.accuracy-accuracy)<1e-10,"Transfer publication mismatch")
        lo,hi=boot_ci(matrix)
        table.append(dict(method=k,n=len(sel),mdd=int(y.sum()),label="BDI",threshold=threshold,
                     auc=matrix.mean(),lo=lo,hi=hi,accuracy=accuracy))
        matrices[k]=matrix
    difference=matrices["ecmad"]-matrices["raw"]
    lo,hi=boot_ci(difference)
    table.append(dict(method="ecmad_minus_raw",n=len(sel),mdd=int(y.sum()),label="BDI",
                 auc=difference.mean(),lo=lo,hi=hi))
    return table


def run(args):
    r=source(args)
    ref=check(args.out/"dependents")
    base=args.out.parent
    files={}
    def get(path,**kw):
        files[str(path.relative_to(base))]=sha(path)
        if path.suffix==".json":return json.loads(path.read_text())
        return pd.read_csv(path,**kw)
    f=base/"tdbrain_ec_ecmad_classifier"
    cfg=get(f/"run_config.json")
    verify_config(cfg)
    maskfile=args.out/"private/mask_audit.csv"
    require(sha(maskfile)==ref["mask_sha"],"Changed mask")
    m=pd.read_csv(maskfile,dtype={"windows":str}).query("method=='classifier' and in_5fold")
    sub=r.merge(m[["id","n_good","kept_cut","windows"]],on="id",validate="one_to_one")
    require(len(sub)==529 and sub.state.eq("ec").all() and sub.pid.nunique()==488 and
           sub.n_good.sum()==15314 and sub.kept_cut.sum()==8,"Changed masked population")
    by=sub.groupby("pid",sort=True)
    n_mdd=by.diagnosis.first().sum()
    pos=sub[sub.diagnosis==1].n_good.sum()
    trained=dict(participants=by.ngroups,recordings=len(sub),windows=int(sub.n_good.sum()),
                 positives=int(pos),negatives=int(sub.n_good.sum()-pos))
    require(n_mdd==314 and pos==9324,"Incorrect window weighting")
    candidates=get(f/"summary/ecmad_candidates.csv").set_index("candidate")
    require(candidates.oof_auroc.idxmax()==SELECT,"Wrong selected model")
    actual=get(f/"summary/validation_oof_methods.csv").query("method=='ecmad'").set_index("participant_id")
    test=get(f/"predictions/test_ensemble.csv").set_index("participant_id")
    frozen=get(f/"summary/metrics.csv").set_index("method")
    scores=[];matches=[]
    for mode,key in [("dev","validation_oof"),("test","test_folds")]:
        a=get(f/("predictions/"+key+".csv"))
        ids=set(a.participant_id)
        h=sub[sub.pid.isin(ids)]
        people=table(h)
        has=h.groupby("pid").kept_cut.any().to_numpy()
        require(len(people)==len(ids) and not any(has & people.y.eq(1)),"Unknown subset")
        for name,k in a.groupby("candidate"):
            by=k.groupby("participant_id")
            p=by.pred_proba.mean()
            require(np.array_equal(p.index,people.index) and np.array_equal(by.label.first(),people.y)
               and by.fold.nunique().eq(1 if mode=="dev" else 5).all(),"Fold mismatch")
            if name==SELECT:
                cur=actual.pred_proba if mode=="dev" else test.ecmad
                require(set(cur.index)==ids and abs(cur-p).max()<1.e-10,"The selected predictions differ")
            y=people.y.to_numpy().astype(bool)
            u=p.to_numpy()
            item,detail=diagnosis(people,u,dict(task="ec",split=mode,condition=name))
            if name in candidates.index:
                old=candidates.loc[name,"oof_auroc" if mode=="dev" else "test_ensemble_auroc"]
                require(abs(old-item["actual"])<1.e-9,"Candidate AUROC mismatch")
            x=people.early.to_numpy()==1
            included=~y&~has
            item.update(remaining_control=int(included.sum()),early_not_kept=int(sum(x&included)),
                late_not_kept=int(sum(~x&included)),auc_never_final=wins(u[y],u[included]).mean(),
                ctrl_auc_never_final=wins(u[x&included],u[~x&included]).mean())
            if mode=="test" and name in ("raw",SELECT):
                threshold=frozen.at["ecmad" if name==SELECT else name,"threshold"]
                item.update(cut=threshold,early_error=int(sum((u>=threshold)&~y&x)),
                         late_error=int(sum((u>=threshold)&~y&~x)))
            scores.append(item);matches.extend(detail)
    out=args.out/"scope"
    transfer_data=transfer(base,get,trained)
    write_tables(out,dict(masked=scores,masked_matched=matches,transfer=transfer_data))
    as_json(out/"receipt.json",dict(code=sha(__file__),helper=sha(Path(__file__).with_name("conditional.py")),
        inputs=files,selected=SELECT,verified=len(scores),affected=trained,source=sha(args.out/"dependents/receipt.json"),
        hashes={k.name:sha(k) for k in out.glob("*.csv")}))
    print("VERIFIED",len(scores),trained)


if __name__=="__main__":
    run(parser().parse_args())
