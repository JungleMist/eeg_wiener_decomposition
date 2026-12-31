"""Feature groups and held-out splits. These functions never use fitted predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .protocol import CH, NAMES, ALL, BANKS, PAIRS, SEED, require

PRIMARY=("raw","ic_u","ic_r","g01_s","g01_c")
DETAILED=PRIMARY+("ic","g01")
CONDITIONS=ALL+tuple(BANKS)+("half",)
TASKS=("state","ec","eo")
POST=("O1","O2","P3","P4","Pz")
OCC=("O1","O2")
FRONT=("Fp1","Fp2","F3","F4","Fz")
FRONTAL_POLES=("Fp1","Fp2")
ABLS=("no_occ_alpha","no_post_alpha","no_front_alpha","no_post_theta",
      "no_post_beta","no_fp","no_activity")


def parts(condition):
    if condition=="half":
        return ("half_left","half_right")
    if condition in BANKS:
        return BANKS[condition]
    require(condition in ALL,"Unrecognized condition "+condition)
    return (condition,)


def names_for(condition):
    return [b+"/"+name for b in parts(condition) for name in NAMES]


def single_columns():
    rows=[]
    for i,col in enumerate(NAMES):
        fields=col.split("_")
        if i<198:
            ch=fields[0]
            family="power" if col.endswith("_power") else col[len(ch)+1:]
            band=fields[1] if family=="power" else "none"
            chans=(ch,)
            require(ch==CH[i//9],"Column remapped incorrectly")
        else:
            family,l,r,band=fields
            chans=(l,r)
            require(chans in PAIRS, "Noncanonical connection")
        rows.append((col,family,band,chans))
    return rows


COLUMNS=single_columns()


def region_mask(region,band,power_only=False):
    return np.array([(b==band and (not power_only or family=="power") and set(ch).issubset(region))
                     for _,family,b,ch in COLUMNS])


def ablation_masks():
    masks={"no_occ_alpha":region_mask(OCC,"alpha",True),
           "no_post_alpha":region_mask(POST,"alpha"),
           "no_front_alpha":region_mask(FRONT,"alpha"),
           "no_post_theta":region_mask(POST,"theta"),
           "no_post_beta":region_mask(POST,"beta"),
           "no_fp":np.array([bool(set(ch).intersection(FRONTAL_POLES)) for *_,ch in COLUMNS]),
           "no_activity":np.array([f=="hjorth_activity" for _,f,b,c in COLUMNS])}
    require([int(masks[k].sum()) for k in ABLS]==[2,11,11,11,11,33,22],"Incorrect mask sizes")
    return masks


MASKS=ablation_masks()


def predictors(pack,condition):
    if condition=="half":
        return np.concatenate([pack["half"],pack["half"]],axis=1)
    return np.concatenate([pack["X"][:,ALL.index(b)] for b in parts(condition)],axis=1)


def fold_indices(df,fold):
    """All states/visits of a participant are held out together. Zero denotes final test."""
    require(fold in range(11),"Bad fold")
    require(df.groupby("pid").fold.nunique().eq(1).all(),"Subject leakage across folds")
    require(df.groupby("pair").size().eq(2).all() and df.groupby("pair").state.nunique().eq(2).all(),
            "Unpaired state")
    train=df.index[(df.fold!=0)&(df.fold!=fold)].to_numpy()
    test=df.index[df.fold.eq(fold)].to_numpy()
    require(len(train)>0 and len(test)>0,"Empty fold")
    require(not set(df.pid[train])&set(df.pid[test]),"Subject leakage")
    require(not (df.fold[train]==0).any(),"Holdout in train")
    require(set(df.pair[train]).isdisjoint(df.pair[test]),"Visit leakage")
    return train,test


def balanced_background(df,train,fold,n_per_class=25):
    """Select one training visit for each of 50 subjects. Use the same keys for all models."""
    tf=df.loc[train]
    rng=np.random.default_rng(SEED+fold)
    ids=[]
    for y in [0,1]:
        pool=sorted(tf.loc[tf.diagnosis.eq(y),"pid"].unique())
        require(len(pool)>=n_per_class,"Background too small")
        ids.extend(rng.choice(pool,n_per_class,replace=False))
    visits=[rng.choice(sorted(tf.loc[tf.pid.eq(pid),"pair"].unique())) for pid in ids]
    bg=tf.index[tf.pair.isin(visits)].to_numpy()
    require(len(bg)==4*n_per_class and set(bg)<=set(train), "Unbalanced background")
    return bg


def indices(df,fold,task):
    train,test=fold_indices(df,fold)
    bg=balanced_background(df,train,fold)
    transfer=None
    if task=="state":
        labels=df.state.eq("ec").to_numpy(np.int8)
    else:
        require(task in ("ec","eo"),"Bad task")
        use=df.state.eq(task).to_numpy()
        labels=df.diagnosis.to_numpy(np.int8)
        train,bg=train[use[train]],bg[use[bg]]
        transfer=test[~use[test]]
        test=test[use[test]]
        require(np.array_equal(df.pair[test].to_numpy(),df.pair[transfer].to_numpy()),
                "Cross-state transfer mixed sessions")
    require(not set(bg)&set(test) and set(bg)<=set(train),"Background leakage")
    return train,test,bg,labels,transfer


def plan(folds):
    for fold in folds:
        for task in TASKS:
            for condition in CONDITIONS:
                yield fold,task,condition,"full"
            for condition in DETAILED:
                for run in (ABLS if task=="state" else ("no_post_alpha","no_fp")):
                    yield fold,task,condition,run
            for condition in ("ic","g01"):
                yield fold,task,condition,"swap"
