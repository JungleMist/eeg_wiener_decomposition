"""Sensitivity to the SHAP reference and fixed-diagnosis model response to switching eye state."""
from __future__ import annotations
import argparse
from pathlib import Path
import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from .attribution import GROUPS,OCC,POST,signed_units,group_contrast
from .design import DETAILED,PRIMARY,TASKS,parts,indices,predictors
from .protocol import ALL,require,as_json,sha
from .features import read_pack
from .quality import check_quality
from .statistics import safe_corr
from .study import Population,write_tables
from .train import path,check_stage,digest


def reference_summary(pop,task,c,z,label,other):
    s,m=signed_units(pop,z,task)
    v=m.mean(0)
    sel=np.tile(OCC,len(parts(c)))
    a,b=s[:,sel].sum(1),s[:,:333].sum(1)
    return dict(task=task,condition=c,reference=label,
        signed_occ=group_contrast(pop,task,a),signed_first=group_contrast(pop,task,b),
        share_first=v[:333].sum()/v.sum(),occ_share=v[sel].sum()/v.sum(),
        active=(v>0).sum(),feature_r=safe_corr(v,other))


def main(root):
    import shap
    from xgboost import XGBClassifier
    check_quality(root,True)
    df,a,h=read_pack(root)
    folder=root/"outputs/models"
    check_stage(folder,"test",digest(h))
    pop=Population(df,"test")
    boot=pop.boot
    anchors=pop.alpha(a["absolute"][:,:,-2:,2].mean(2))
    oz=pop.alpha(a["oz"][:,:,2].mean(1))
    sensitivity,paired=[],[]
    worst=0.
    replicates=[]
    for t in TASKS:
        tr,te,bg,y,other=indices(df,0,t)
        for c in DETAILED:
            z=pop.read(folder,df,t,c)
            X=predictors(a,c)
            sc=StandardScaler().fit(X[tr])
            xb,xe=sc.transform(X[bg]),sc.transform(X[te])
            sub=path(folder,(0,t,c,"full"))
            model=XGBClassifier(n_jobs=1,device="cpu")
            model.load_model(sub/"model.ubj")
            model.set_params(n_jobs=1,device="cpu")
            cfg=json.loads(model.get_booster().save_config())["learner"]["generic_param"]
            require(cfg["device"]=="cpu" and int(cfg["nthread"])==1,"Unexpected reload device")
            require(np.max(abs(model.predict_proba(xe)[:,1]-z["p"]))<1e-6,"Holdout mismatch")
            old=signed_units(pop,z,t)[1].mean(0)
            sensitivity.append(reference_summary(pop,t,c,z,"interventional",old))
            tree=shap.TreeExplainer(model,model_output="raw",feature_perturbation="tree_path_dependent")
            phi=tree.shap_values(xe,check_additivity=True)
            err=np.max(abs(phi.astype(float).sum(1)+float(tree.expected_value)-z["margin"]))
            worst=max(worst,float(err))
            require(err<1e-4,"Path-dependent SHAP mismatch")
            sensitivity.append(reference_summary(pop,t,c,dict(z,phi=phi),"tree_path_dependent",old))
            if t=="state":
                continue
            cross=sc.transform(X[other])
            alt=model.predict_proba(cross)[:,1]
            require(np.max(abs(alt-z["px"]))<1e-6,"Cross-state probability changed")
            cp=model.predict(cross,output_margin=True)
            explainer=shap.TreeExplainer(model,data=xb,feature_perturbation="interventional",model_output="raw")
            cv=np.asarray(explainer.shap_values(cross,check_additivity=True),float)
            err=np.max(abs(cv.sum(1)+float(explainer.expected_value)-cp))
            worst=max(worst,float(err))
            require(err<1e-4,"Nonadditive transferred explanation")
            orient=1 if t=="ec" else -1
            changes=orient*pop.avg(z["phi"]-cv)
            prob=orient*pop.avg(z["p"]-alt)
            logit=orient*pop.avg(z["margin"]-cp)
            require(np.max(abs(changes.sum(1)-logit))<2e-4,"Shift not additive")
            oa=changes[:,np.tile(OCC,len(parts(c)))].sum(1)
            post=changes[:,np.tile(POST,len(parts(c)))].sum(1)
            fp=changes[:,np.tile(GROUPS["fp_all"],len(parts(c)))].sum(1)
            u=pop.avg(z["p"])
            v=pop.avg(alt)
            base_profile=pop.avg(abs(z["phi"])).mean(0)
            other_profile=pop.avg(abs(cv)).mean(0)
            paired.append(dict(training_state=t,n=pop.n,condition=c,
                    **boot.mean("p_ec_minus_eo",prob),**boot.mean("abs_p_shift",abs(prob)),
                    **boot.mean("logit_ec_minus_eo",logit),**boot.mean("signed_occ",oa),
                    **boot.mean("signed_post",post),**boot.mean("signed_fp",fp),
                    **boot.mean("changed_05",((u>=.5)!=(v>=.5)).astype(float)),
                    rho_p=safe_corr(u,v),rho_phi=safe_corr(base_profile,other_profile),
                    rho_oz_shift=safe_corr(logit,oz),rho_oz_oa=safe_corr(oa,oz),
                    rho_own=safe_corr(oa,anchors[:,ALL.index(c)]) if c in PRIMARY else np.nan))
            replicates.append((t,c,changes,prob))
    dest=root/"outputs/readout"
    write_tables(dest,dict(reference_choice=sensitivity,within_person_mdd=paired))
    np.savez_compressed(root/"outputs/readout_private.npz",**{t+"_"+c:v for t,c,v,p in replicates})
    receipt=dict(pack=h,max_error=worst,models=21,transfers=len(paired),source=sha(__file__),
                 hashes={p.name:sha(p) for p in dest.glob("*.csv")})
    as_json(dest/"readout.json",receipt)
    print("SEALED fixed models",receipt,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    main(cli.parse_args().root)
