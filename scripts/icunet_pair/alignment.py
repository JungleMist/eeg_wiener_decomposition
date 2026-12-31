"""Exploratory paired difference of SHAP–Oz rank correlations and covariate checks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .attribution import OCC,POST,signed_units
from .design import PRIMARY,parts
from .periods import read_corrected
from .protocol import ALL,require,as_json,sha
from .statistics import rank_weighted,safe_corr,est
from .study import Population,write_tables
from .train import check_stage,digest


def samples(w,x,y):
    """Resampled midranks computed with the exact multiplicity of each paired individual."""
    out=[]
    for j in range(0,len(w),250):
        u=w[j:j+250]
        a,b=rank_weighted(u,x)-.5,rank_weighted(u,y)-.5
        denom=np.sqrt((u*a*a).sum(1)*(u*b*b).sum(1))
        out.extend(np.divide((u*a*b).sum(1),denom,out=np.full(len(u),np.nan),where=denom>1e-12))
    return np.asarray(out)


def covariate_rho(a,b,design):
    # Pearson correlation of residualized ranks. Partial correlations are descriptive only.
    vectors=rankdata(np.c_[a,b],axis=0)
    residual=vectors-design@np.linalg.lstsq(design,vectors,rcond=None)[0]
    if np.min(residual.std(axis=0))<1e-9:
        return np.nan
    return np.corrcoef(residual.T)[0,1]


def design(pop,a):
    d=pop.v.loc[pop.first,["age","gender"]].to_numpy(float)
    require(np.isfinite(d).all(),"Incomplete first-visit demographics")
    phase=pop.alpha(a["frontal"].mean(1))
    peak=pop.alpha(a["peak"][:,0]**2)
    orig=pop.avg(np.sum(~a["keep"][pop.ec],1)-np.sum(~a["keep"][pop.eo],1))
    folds=pd.get_dummies(pop.fold,drop_first=True,dtype=float).to_numpy()
    x=np.c_[np.ones(pop.n),folds,pop.y,d[:,1],rankdata(d[:,0])/pop.n]
    adj=np.c_[x,rankdata(np.c_[phase,peak,orig],axis=0)/pop.n]
    return x,adj


def compare(pop,obs,draws,kind,table):
    for left,right in [("g01","ic"),("g01","zero"),("g01_s","ic_u"),("g01_c","ic_r"),
                       ("ic_u","ic_r"),("g01_s","g01_c")]:
        if left not in obs or right not in obs:
            continue
        v=draws[left]-draws[right]
        use=np.isfinite(v)
        require(use.mean()>.98,"Degenerate rank statistic")
        table.append(dict(**pop.metadata,endpoint=kind,left=left,right=right,n_valid=use.sum(),
                    **est("difference",obs[left]-obs[right],v[use])))


def main(root):
    df,a,h=read_corrected(root)
    folder=root/"outputs/models"
    for k in ("dev","test"):
        check_stage(folder,k,digest(h))
    out,results=[],[]
    for split in ["dev","test"]:
        pop=Population(df,split)
        base,adj=design(pop,a)
        oz=pop.alpha(a["oz"][:,:,2].mean(1))
        w=pop.boot.w
        stats={q:{} for q in ("db_oz","occ_oz","post_oz")}
        res={q:{} for q in stats}
        for c in PRIMARY+("ic","zero","g01"):
            z=pop.read(folder,df,"state",c)
            v=signed_units(pop,z,"state")[0]
            n=len(parts(c))
            values={"occ_oz":v[:,np.tile(OCC,n)].sum(1),"post_oz":v[:,np.tile(POST,n)].sum(1)}
            row=dict(**pop.metadata,condition=c)
            if c in PRIMARY:
                i=ALL.index(c)
                own=pop.alpha(a["occ"][:,i].mean(-1))
                values["db_oz"]=own
                rel=pop.average_delta(a["X"][:,i,:][:,OCC].mean(-1))
                row.update(relative_ec_eo=rel.mean(),rho_relative_db=safe_corr(rel,own),
                    rho_shap_relative=safe_corr(values["occ_oz"],rel),
                    rho_shap_db=safe_corr(values["occ_oz"],own))
            for k,y in values.items():
                r=safe_corr(y,oz)
                draws=samples(w,y,oz)
                valid=np.isfinite(draws)
                require(valid.mean()>.98,"Undefined Oz rank correlation")
                row.update(est(k,r,draws[valid]))
                row[k+"_case_mix"]=covariate_rho(y,oz,base)
                row[k+"_with_fp_and_peaks"]=covariate_rho(y,oz,adj)
                stats[k][c]=r
                res[k][c]=draws
            out.append(row)
        for k in stats:
            compare(pop,stats[k],res[k],k,results)
    dest=root/"outputs/alignment"
    write_tables(dest,dict(alignment=out,alignment_diff=results))
    as_json(dest/"alignment.json",dict(pack=h,code=sha(__file__),
            hashes={p.name:sha(p) for p in dest.glob("*.csv")}))
    print(pd.DataFrame(results).query("left=='g01' and right=='ic'").to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    main(cli.parse_args().root)
