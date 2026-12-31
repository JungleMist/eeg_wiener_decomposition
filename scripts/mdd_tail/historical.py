"""Audit archival patient-level predictions and SHAP tables without reusing old training inputs."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import require,sha,as_json,CH,NAMES,WELCH,PAIRS
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.study import write_tables
from scripts.icunet_pair.statistics import est,reduce_mean
from .legacy_wave import CONDITIONS,BANKS,PHASES
from .legacy_features import BANDS
from .inventory import checked_files,parser
from .cohort import Cohort,diff
from .importance import masses


def source(args):
    manifest,_=checked_files(args)
    d=args.out
    src=json.loads((d/"localization.json").read_text())
    verify=json.loads((d/"replay.json").read_text())
    files={"audit":"replay.csv","flat":"flat_classified.csv","history":"archive.csv"}
    require(all(sha(d/"private"/k)==v for k,v in src.items()) and verify["groups"]==170240
            and verify["status_matched"]==936320 and verify["n"]==4256 and
            all(sha(d/"private"/name)==verify[key] for key,name in files.items()),
            "Missing historical diagnostics")
    df=pd.read_csv(d/"private/recordings.csv")
    require(np.array_equal(df.id,manifest.id) and np.array_equal(df.sha,manifest.sha),"Original order mismatch")
    return df


def historical_names(k):
    banks=tuple(BANKS[j] for j in CONDITIONS[k])
    names=list(NAMES) if len(banks)==1 else [b.split("_")[-1]+":"+c for b in banks for c in NAMES]
    return banks,names


def run(args):
    ensure_cpu()
    df=source(args)
    out=args.out/"history"
    scores=[]; contrasts=[]; attribution=[]; segments=[]; shares=[]; files={}
    def get(path):
        files[str(path.relative_to(args.out.parent))]=sha(path)
        return pd.read_csv(path)
    directory=args.out.parent/"mdd_coherent_share_delta"
    old_shares=get(directory/"participant_band_share.csv")
    tests=get(directory/"coherent_share_class_tests.csv")
    for state in ("ec","eo"):
        root=args.out.parent/f"mdd_{state}_cv"
        folder=root/"summary"
        global_table=get(folder/"holdout_comparison.csv").set_index(["method","condition"])
        for split,name in (("dev","validation_oof"),("test","holdout")):
            pop=Cohort(df,state,split)
            for method in ("xgboost","eegnet"):
                values={}
                for k in CONDITIONS:
                    prefix=method+"_"+k
                    frame=get(folder/(prefix+"_"+name+".csv")).sort_values("participant_id")
                    require(np.array_equal(frame.participant_id,pop.ids) and np.array_equal(frame.true_label,pop.y)
                            and np.array_equal(frame.n_epochs,pop.counts)
                            and (split!="dev" or np.array_equal(frame.fold,pop.f)),"History mismatch "+prefix)
                    p=frame.pred_proba.to_numpy(float)
                    meta=dict(**pop.meta,method=method,condition=k)
                    row,loss,bs=pop.empirical(p)
                    if split=="test":
                        require(abs(global_table.loc[(method,k),"auroc"]-row["auc"])<1e-10,"Original AUROC drift")
                        if method=="xgboost":
                            banks,names=historical_names(k)
                            table=get(folder/(prefix+"_shap_items.csv")).set_index("item")
                            require(table.index.is_unique and set(table.index)==set(names) and
                                    table.n_subjects.eq(pop.n).all(),"Archived SHAP columns changed")
                            mass,_=masses(table.loc[names,"mean_abs_shap"].to_numpy()[None],banks)
                            attribution.append(dict(**meta,**mass))
                    scores.append(dict(**meta,**row))
                    segments.append(dict(**meta,**pop.overlap(p)))
                    values[k]=row,loss,bs,p
                for k in CONDITIONS:
                    if k=="raw":continue
                    contrasts.append(dict(**pop.meta,method=method,left=k,right="raw",**diff(values[k],values["raw"])))
        pop=Cohort(df,state,"all")
        for phase in PHASES:
            for band in BANDS:
                subset=lambda x:x[x.dataset.eq(state)&x.phase.eq(phase)&x.band.eq(band)]
                r=subset(old_shares).sort_values("participant_id")
                require(np.array_equal(r.participant_id,pop.ids) and np.array_equal(r.label,pop.y),
                        "Coherent-share source population mismatch")
                v=r.share.to_numpy()
                row,bs=pop.share(v)
                q=subset(tests).iloc[0]
                require(abs(row["gap"]-q.delta_control_minus_mdd)<1e-9 and abs(row["d"]-q.cohens_d)<1e-8,
                        "Original coherent share changed")
                same=pop.early
                sub=v[same&(pop.y==0)].mean()-v[pop.y==1].mean()
                shares.append(dict(**pop.meta,phase=phase,band=band,**row,bh=q.p_fdr_all_bands,
                               ctrl_same_mean=v[(pop.y==0)&same].mean(),same_clock_gap=sub,
                               ctrl_late_mean=v[(pop.y==0)&~same].mean()))
    config=args.out.parent/"mdd_ec_cv/run_config.json"
    original=json.loads(config.read_text())
    require(tuple(original["channels"])==CH and tuple(map(tuple,original["symmetric_pairs"]))==PAIRS and
            original["source_sha256"]==sha(config.parent/"source_files.csv"),"Old contract changed")
    files["mdd_ec_cv/run_config.json"]=sha(config)
    write_tables(out,dict(scores=scores,contrasts=contrasts,clock_support=segments,importance=attribution,
                          shares=shares))
    as_json(out/"receipt.json",dict(code=sha(__file__),inputs=files,source=sha(args.out/"replay.json"),
          read_only=True,people_scores=len(scores),share_groups=len(shares),
          hashes={f.name:sha(f) for f in out.glob("*.csv")}))
    print("VERIFIED",len(scores),len(segments),len(contrasts),len(attribution),len(shares))
    print(pd.DataFrame(segments).query("condition in ('raw','g0.1_combo')")[
          ["state","split","method","condition","shared_auc","other_auc","n_early_control","p_early_control",
           "p_late_control"]].round(4).to_string(index=False))


if __name__=="__main__":
    run(parser().parse_args())
