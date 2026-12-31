"""Signed paired attribution, bank order controls and region/band summaries."""
from __future__ import annotations

from itertools import combinations
import numpy as np
from scipy.stats import rankdata

from .design import COLUMNS, MASKS, DETAILED, PRIMARY, parts, region_mask
from .features import BANDS
from .protocol import CH,ALL,require
from .statistics import safe_corr,est

OCC=MASKS["no_occ_alpha"]
POST=MASKS["no_post_alpha"]
POWER=np.array([family=="power" for _,family,b,ch in COLUMNS])
BAND=np.array([b for _,family,b,ch in COLUMNS])
ALPHA=POWER&(BAND=="alpha")
FAMILY=np.array([family for _,family,b,ch in COLUMNS])
GROUPS={
    "occ_alpha":OCC,"post_alpha":POST,"front_alpha":MASKS["no_front_alpha"],
    "fp_all":MASKS["no_fp"],"fp_delta":region_mask({"Fp1","Fp2"},"delta",True),
    "all_power":POWER,"activity":MASKS["no_activity"],
    "posterior_all":np.array([all(c in {"O1","O2","P3","P4","Pz"} for c in ch)
                              for _,family,b,ch in COLUMNS]),
    **{"band_"+b:BAND==b for b in BANDS},**{"power_"+b:POWER&(BAND==b) for b in BANDS},
    **{"family_"+f:FAMILY==f for f in np.unique(FAMILY)}
}


def signed_units(pop,z,task):
    """State sides are EC then EO, or permuted positive then negative. Preserve additivity."""
    phi=z["phi"]
    if task=="state":
        y=z["y"]
        require((y[0::2]+y[1::2]==1).all(),"Unpaired label")
        sign=(2*y[::2]-1).astype(float)
        units=pop.avg((phi[::2]-phi[1::2])*sign[:,None])
        abs_units=pop.avg((abs(phi[::2])+abs(phi[1::2]))*.5)
        m=pop.avg((z["margin"][::2]-z["margin"][1::2])*sign)
        require(np.max(abs(units.sum(1)-m))<2e-4,"Contrast not additive")
        return units,abs_units
    require(np.array_equal(z["y"],pop.y[pop.code]),"Diagnosis changed")
    return pop.avg(phi),pop.avg(abs(phi))


def positive_prob(pop,z,task):
    p=pop.reduce(z["p"],task)
    if task=="state":
        y=pop.avg(z["y"][::2])
        require(np.isin(y,[0,1]).all(),"Inconsistent within-person swap")
        return np.where(y[:,None]==1,p,p[:,::-1])
    return p


def group_contrast(pop,task,x):
    if task=="state":
        return x.mean(axis=0)
    return x[pop.y==1].mean(axis=0)-x[pop.y==0].mean(axis=0)


def contrast_stats(pop,task,x,name):
    if task=="state":
        return pop.boot.mean(name,x)
    w=pop.boot.w
    y=pop.y.astype(bool)
    boots=(w[:,y]@x[y])/y.mean()-(w[:,~y]@x[~y])/(~y).mean()
    return est(name,group_contrast(pop,task,x),boots)


def bank_stat(pop,abs_unit,denom,boot_denom):
    m=abs_unit.sum(1)
    return est("share",m.mean()/denom,(pop.boot.w@m)/boot_denom)


def importance(pop,t,c,z,measured,tables):
    tag=dict(**pop.metadata,task=t,condition=c)
    pieces=parts(c)
    signed,mags=signed_units(pop,z,t)
    denom=mags.sum(1).mean()
    require(denom>0,"No attribution")
    boot_denom=pop.boot.w@mags.sum(1)
    prof=mags.mean(0)
    dif=group_contrast(pop,t,signed)
    ranks=rankdata(-prof,method="average")
    oamask=np.tile(OCC,len(pieces))
    signed_oa=signed[:,oamask].sum(1)
    signed_post=signed[:,np.tile(POST,len(pieces))].sum(1)
    fold_sums=[]
    vecs=[]
    for fold in sorted(set(pop.fold)):
        take=pop.fold==fold
        v=mags[take].mean(0)
        vecs.append(v)
        fpos=pop.y[take]==1
        signed_fold=(signed_oa[take].mean() if t=="state" else
                     signed_oa[take][fpos].mean()-signed_oa[take][~fpos].mean())
        share=v[:333].sum()/v.sum()
        fold_sums.append((share,signed_fold))
        tables["fold_shap"].append(dict(**tag,fold=fold,n_fold=take.sum(),first_share=share,
            occ_share=v[oamask].sum()/v.sum(),signed_occ=signed_fold,nonzero=(v>0).sum()))
    cross=[safe_corr(a,b) for a,b in combinations(vecs,2)]
    row=dict(**tag,abs_all=denom,nonzero=int((prof>0).sum()),width=len(prof),occ_share=prof[oamask].sum()/denom,
        **contrast_stats(pop,t,signed_oa,"signed_occ"),**contrast_stats(pop,t,signed_post,"signed_post"),
        **contrast_stats(pop,t,signed.sum(1),"signed_total"),
        min_first_share=min(a for a,b in fold_sums),max_first_share=max(a for a,b in fold_sums),
        positive_folds=sum(b>0 for a,b in fold_sums),n_folds=len(fold_sums),
        fold_spearman=np.median(cross) if cross else np.nan)
    if t=="state":
        row.update(positive_n=(signed_oa>0).sum(),zero_n=(signed_oa==0).sum(),
            **pop.boot.mean("positive",(signed_oa>0).astype(float)),
            **pop.boot.rho("oz_r",signed_oa,measured["oz"]))
        if c in ALL:
            d=measured["db"][:,ALL.index(c)]
            row.update(**pop.boot.rho("own_r",signed_oa,d))
    tables["attribution"].append(row)
    for j,b in enumerate(pieces):
        sl=slice(333*j,333*(j+1))
        u=signed[:,sl]
        ma=mags[:,sl]
        v=prof[sl]
        bank=dict(**tag,bank=b,order=j)
        s=u[:,OCC].sum(1)
        row=dict(**bank,abs_sum=v.sum(),**bank_stat(pop,ma,denom,boot_denom),
                 **contrast_stats(pop,t,s,"signed_occ"),**contrast_stats(pop,t,u.sum(1),"signed_all"),
                 occ_share=v[OCC].sum()/denom,post_share=v[POST].sum()/denom,
                 own_occ_share=v[OCC].sum()/v.sum() if v.sum()>0 else np.nan)
        if t=="state":
            k=ALL.index(b) if b in ALL else 0
            delta=measured["channels"][:,k,:,2].mean(0)
            row.update(rho_22=safe_corr(delta,v[ALPHA]),rho_own=safe_corr(s,measured["db"][:,k]),
                       rho_oz=safe_corr(s,measured["oz"]),rho_signed22=safe_corr(delta,dif[sl][ALPHA]))
        tables["banks"].append(row)
        for label,mask in GROUPS.items():
            group=v[mask].sum()
            tables["groups_shap"].append(dict(**bank,group=label,ncol=mask.sum(),
                        nonzero=(v[mask]>0).sum(),mean_abs_sum=group,share=group/denom,
                        per_col=group/mask.sum(),signed_contrast=dif[sl][mask].sum()))
        for ix,(name,family,band,ch) in enumerate(COLUMNS):
            tables["features_shap"].append(dict(split=pop.split,task=t,condition=c,bank=b,
                 feature=name,family=family,band=band,channel_pair="-".join(ch),mean_abs=v[ix],
                 share=v[ix]/denom,signed_contrast=dif[sl][ix],rank=ranks[sl][ix]))
    return dict(profile=prof,signed=signed_oa,post=signed_post,bank_delta=signed[:,:333].sum(1),
                first_mass=mags[:,:333].sum(1),total_mass=mags.sum(1),top=prof.argmax())


def check_order(pop,t,c,z,original,tables):
    sign,mags=signed_units(pop,z,t)
    profile=mags.mean(0)
    b=parts(c)[0]
    a=original["profile"]
    base=a[:333].sum()/a.sum()
    after=profile[:333].sum()/profile.sum()
    pre=pop.boot.w@original["first_mass"]/(pop.boot.w@original["total_mass"])
    post=pop.boot.w@mags[:,:333].sum(1)/(pop.boot.w@mags.sum(1))
    prob=positive_prob(pop,z,t)
    tables["order"].append(dict(**pop.metadata,task=t,condition=c,bank=b,first_share_before=base,
                first_share_after=after,**est("delta_share",after-base,post-pre),
                mean_abs_prob_shift=np.mean(abs(original["p"]-prob)),
                max_abs_prob_shift=abs(original["p"]-prob).max(),
                profile_r=safe_corr(profile,a),
                signed_before=group_contrast(pop,t,original["signed"]),
                signed_after=group_contrast(pop,t,sign[:,np.tile(OCC,2)].sum(1))))
