"""Held-out physiological anchors, cancellation diagnostics and sensitivity strata."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .design import FRONT, POST, OCC, PRIMARY
from .features import BANDS
from .protocol import ALL, BANKS, CH, require
from .statistics import Bootstrap, safe_corr
from .study import trajectory_corr

FOLD_NAMES={0:"test",**{i:"dev" for i in range(1,11)}}


def indices(channels):
    return [CH.index(ch) for ch in channels]


def masks_for(root,df,a,pop,dev):
    audit=root/"outputs/audit"
    repairs=pd.read_csv(audit/"waves_ridge.csv")
    touched=set(df.pid[df.id.isin(repairs.id[repairs.phase.eq(.1)])])
    all_touched=set(df.pid[df.id.isin(repairs.id)])
    m=np.mean(a["frontal"],axis=1)
    cutoff=np.median(dev.avg((m[dev.ec]+m[dev.eo])/2))
    raw_bad=pd.read_csv(audit/"source.csv").set_index("id").loc[df.id].over200.to_numpy()
    f=pop.avg((m[pop.ec]+m[pop.eo])/2)
    clean=a["keep"].all(axis=1)
    binary=pop.avg(clean[pop.ec]&clean[pop.eo])==1
    multiple=np.bincount(pop.code)>1
    masks={"all":np.ones(pop.n,bool),"MDD":pop.y==1,"control":pop.y==0,
           "no_retry_g01":~np.isin(pop.ids,list(touched)),"no_retry_any":~np.isin(pop.ids,list(all_touched)),
           "no_raw_peak_filtered":binary,"no_peak_unfiltered":pop.avg(raw_bad[pop.ec]+raw_bad[pop.eo])==0,
           "low_fp_delta":f<cutoff,"high_fp_delta":f>=cutoff,"one_visit":~multiple,
           "first_age_lt45":pop.v.age.to_numpy()[pop.first]<45,
           "first_age_ge45":pop.v.age.to_numpy()[pop.first]>=45}
    return masks,cutoff


def channel_deltas(pop,a):
    return pop.alpha(a["absolute"])


def direct(pop,a,tables):
    tag=pop.metadata
    boot=pop.boot
    powers=a["absolute"]
    occ=powers[:,:,indices(OCC),2].mean(axis=-1)
    require(np.allclose(occ,a["occ"].mean(axis=-1),rtol=1e-7,atol=1e-12),
            "Occipital anchor discrepancy")
    ec,eo=pop.ec,pop.eo
    oz=a["oz"][:,:,2]
    ref=pop.alpha(oz.mean(axis=1))
    tables["reference"].append(dict(**tag,**boot.mean("oz_db",ref),
        **boot.mean("positive",(ref>0).astype(float)),oz_median_db=np.median(ref),
        ec_uv2=pop.avg(oz[ec].mean(1)).mean(),eo_uv2=pop.avg(oz[eo].mean(1)).mean()))
    d=pop.alpha(occ)
    u,v=pop.avg(occ[ec]),pop.avg(occ[eo])
    linear=u-v
    posterior=pop.alpha(powers[:,:,indices(POST)].mean(axis=2))
    anterior=pop.alpha(powers[:,:,indices(FRONT)].mean(axis=2))
    fp=pop.alpha(powers[:,:,:2].mean(axis=2))
    channels=channel_deltas(pop,a)
    tracks=trajectory_corr(a["occ"],oz[:,None,:])
    eog=pop.avg(a["eog"][ec])
    valid=a["keep"].sum(axis=1)
    enough=(valid[ec]>=5)&(valid[eo]>=5)
    clean=(a["occ"]*a["keep"][:,None,:]).sum(-1)/np.maximum(1,valid[:,None])
    book=pd.DataFrame(index=pop.ids)
    age=pop.v.loc[pop.first,"age"].to_numpy()
    sex=pop.v.loc[pop.first,"gender"].to_numpy()
    for category in [0,1]:
        flag=pop.y==category
        tables["case_mix"].append(dict(**tag,group=category,n_group=flag.sum(),
            visits=flag[pop.code].sum(),repeated=(np.bincount(pop.code)[flag]>1).sum(),
            age_mean=age[flag].mean(),age_sd=age[flag].std(ddof=1),gender1=sex[flag].sum(),
            age_min=age[flag].min(),age_max=age[flag].max()))
    for j,b in enumerate(ALL):
        effect=d[:,j]
        ec_corr=pop.avg(tracks[ec,j])
        eo_corr=pop.avg(tracks[eo,j])
        slope=linear[:,j]
        good=pop.v.loc[enough,["pid"]].copy()
        ratio=10*np.log10(clean[ec[enough],j]/clean[eo[enough],j])
        good["effect"]=ratio
        kept=good.groupby("pid").effect.mean()
        clean_boot=Bootstrap(pop.y[np.isin(pop.ids,kept.index)])
        row=dict(**tag,condition=b,**boot.mean("db",effect),median_db=np.median(effect),
            **boot.mean("delta_db_raw",effect-d[:,0]),**boot.mean("positive",(effect>0).astype(float)),
            pos_n=(effect>0).sum(),zeros=(effect==0).sum(),**boot.mean("ec_uv2",u[:,j]),
            **boot.mean("eo_uv2",v[:,j]),**boot.mean("diff_uv2",slope),median_diff_uv2=np.median(slope),
            **boot.mean("delta_linear_raw",slope-linear[:,0]),
            **boot.rho("oz_r",effect,ref),**boot.mean("track_ec",ec_corr),**boot.mean("track_eo",eo_corr),
            **boot.mean("post_alpha",posterior[:,j,2]),
            **boot.mean("front_alpha",anterior[:,j,2]),
            **boot.mean("post_front",posterior[:,j,2]-anterior[:,j,2]),
            **boot.mean("post_alpha_theta",posterior[:,j,2]-posterior[:,j,1]),
            **boot.mean("post_alpha_beta",posterior[:,j,2]-posterior[:,j,3]),
            **boot.mean("fp_delta",fp[:,j,0]),**boot.mean("eog_v",eog[:,j,0]),
            **boot.mean("eog_h",eog[:,j,1]),**boot.mean("eog_v_rawdiff",eog[:,j,0]-eog[:,0,0]),
            **boot.mean("eog_h_rawdiff",eog[:,j,1]-eog[:,0,1]),
            n_mask=len(kept),paired_visits_mask=int(enough.sum()),
            **clean_boot.mean("db_mask",kept.to_numpy()),**boot.mean("first_db",
            10*np.log10(occ[ec[pop.first],j]/occ[eo[pop.first],j])))
        tables["signal"].append(row)
        for k,ch in enumerate(CH):
            for m,band in enumerate(BANDS):
                vals=channels[:,j,k,m]
                tables["channel_effects"].append(dict(**tag,condition=b,channel=ch,band=band,
                        db=vals.mean(),pos=(vals>0).mean(),median=np.median(vals)))
        book[b]=effect
    for c,(b1,b2) in BANKS.items():
        j,k=map(ALL.index,[b1,b2])
        cross=a["cross"][:,list(BANKS).index(c)].mean(axis=-1)
        require(np.allclose(occ[:,j]+occ[:,k]+cross,occ[:,0],rtol=3e-5,atol=2e-5),
                "Independent cross-spectrum disagrees with raw")
        require((abs(cross)<=2*np.sqrt(occ[:,j]*occ[:,k])+2e-5*np.maximum(1.,occ[:,0])).all(),
                "Nonphysical power cancellation")
        term=pop.average_delta(cross)
        require(np.all(abs(term+linear[:,j]+linear[:,k]-linear[:,0])<=
                       4e-5*(1.+u[:,0]+v[:,0])),"Unbalanced linear contrast")
        tables["cross_power"].append(dict(**tag,condition=c,first=b1,second=b2,
            **boot.mean("raw",linear[:,0]),**boot.mean("first_delta",linear[:,j]),
            **boot.mean("second_delta",linear[:,k]),**boot.mean("cross_delta",term),
            ec_cross=pop.avg(cross[ec]).mean(),eo_cross=pop.avg(cross[eo]).mean(),
            **boot.mean("first_minus_second_db",d[:,j]-d[:,k]),
            rho_branches=safe_corr(d[:,j],d[:,k]),
            **boot.mean("eog_v_first_minus_second",eog[:,j,0]-eog[:,k,0]),
            **boot.mean("eog_h_first_minus_second",eog[:,j,1]-eog[:,k,1])))
    for b1 in PRIMARY:
        for b2 in PRIMARY:
            if PRIMARY.index(b1)<=PRIMARY.index(b2):
                continue
            j,k=map(ALL.index,[b1,b2])
            tables["direct_contrasts"].append(dict(**tag,left=b1,right=b2,
                    **boot.mean("db_difference",d[:,j]-d[:,k]),
                    **boot.mean("linear_difference",linear[:,j]-linear[:,k]),
                    **boot.mean("abs_deviation_raw",abs(d[:,j]-d[:,0])-abs(d[:,k]-d[:,0])),
                    **boot.mean("abs_deviation_oz",abs(d[:,j]-ref)-abs(d[:,k]-ref)),
                    **boot.mean("vertical_difference",eog[:,j,0]-eog[:,k,0])))
    return dict(alpha=book.to_dict(orient="list"),db=d,channels=channels,oz=ref,eog=eog,
                linear=linear,age=age,sex=sex)
