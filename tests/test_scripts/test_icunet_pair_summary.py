"""Purely synthetic, no classifier fitting and no EEG data or cache required."""
from collections import defaultdict
import numpy as np
import pandas as pd

from scripts.icunet_pair.attribution import importance,positive_prob,check_order
from scripts.icunet_pair.design import PRIMARY,DETAILED,parts
from scripts.icunet_pair.outcomes import primary,strata
from scripts.icunet_pair.physiology import direct
from scripts.icunet_pair.protocol import ALL,BANKS
from scripts.icunet_pair.statistics import Bootstrap
from scripts.icunet_pair.study import Population
from scripts.icunet_pair.verify_results import exact_stats


def paired_design():
    df=pd.DataFrame([dict(pid=f"p{i:03d}",state=state,diagnosis=i%2,session=f"s{j}",
                          pair=f"p{i:03d}s{j}",age=i/2+18.,gender=i%2,fold=0)
                     for i in range(98) for j in range(1+(i%10==0)) for state in ("ec","eo")])
    return df


def test_period_inference_and_joint_deletion():
    df=paired_design()
    pop=Population(df,"test")
    pop.boot=Bootstrap(pop.y,n_boot=60)
    rng=np.random.default_rng(31)
    raw=rng.lognormal(0,.03,(len(df),1,22,5))
    raw[pop.ec,0,-2:,2]*=2
    gains=np.r_[1,np.tile([.8,.2],6)]
    matrix=raw*gains[None,:,None,None]**2
    z=matrix[:,:,-2:,2].mean(2)
    track=rng.uniform(.9,1.1,(len(df),1,30))
    track=track/track.mean(2,keepdims=True)
    oz=rng.uniform(.8,1.2,(len(df),30,5))
    oz[:,:,2]=track[:,0,:]*z[:,0,None]
    a=dict(absolute=matrix,occ=z[...,None]*track,keep=np.ones((len(df),30),bool),
           oz=oz,cross=np.tile(.32*z[:,0,None,None]*track,(1,len(BANKS),1)),
           eog=rng.uniform(.05,.6,(len(df),len(ALL),2)))
    tabs=defaultdict(list)
    signal=direct(pop,a,tabs)
    assert len(tabs["signal"])==13 and len(tabs["cross_power"])==6
    assert np.allclose(signal["db"],signal["oz"][:,None])
    assert tabs["signal"][0]["pos_n"]==98 and tabs["signal"][1]["track_ec"]==1
    models={}
    y=df.state.eq("ec").to_numpy(np.int8)
    for c in DETAILED:
        phi=rng.normal(0,.01,(len(df),333*len(parts(c))))
        phi[:,182]+=2*y-1
        z=dict(phi=phi,p=.2+.6*y,margin=phi.sum(1)+1,y=y)
        models[c]=importance(pop,"state",c,z,signal,tabs)
        models[c].update(p=positive_prob(pop,z,"state"),loss=np.full(98,.3))
        if c in BANKS:
            check_order(pop,"state",c,z,models[c],tabs)
    primary(pop,signal,dict(state=models),tabs)
    strata(pop,{"all":np.ones(98,bool)},3.,signal,dict(state=models),tabs)
    assert len(tabs["primary"])==10 and all(z["positive"]==98 for z in tabs["primary"])
    assert len(tabs["strata"])==7 and len(tabs["banks"])==9 and len(tabs["order"])==2
    assert all(abs(z["delta_share"])<1e-12 for z in tabs["order"])
    assert all(z["auc"]==1 for z in tabs["strata"])


def test_independent_subject_aggregate():
    df=paired_design()
    y=df.state.eq("ec").to_numpy(np.int8)
    z=df.assign(pred=.2+.6*y,phi=.5*y,first=.3,magnitude=.8)
    meta,delta=exact_stats(z,"state")
    assert meta["auc"]==1 and meta["paired"]==1 and meta["bacc"]==1
    assert np.isclose(meta["share"],.375) and len(delta)==98 and delta.eq(.5).all()
    m=df[df.state=="ec"].copy()
    dx=m.assign(pred=.2+.6*m.diagnosis,transfer=.7-.5*m.diagnosis,
                phi=.5*m.diagnosis,first=.3,magnitude=.8)
    meta,delta=exact_stats(dx,"ec")
    assert delta is None and meta["cross_auc"]==0 and meta["signed_occ"]==.5


def test_boundary_pair_order_and_peak_timebase():
    from scripts.icunet_pair.boundary import Group
    from scripts.icunet_pair.middle import summarize
    rows=pd.DataFrame([dict(pid=f"p{i:03d}",pair=f"p{i:03d}_1",fold=0 if i<71 else 1+(i%10),
                            state=s,diagnosis=i%2) for i in range(364) for s in ["ec","eo"]])
    assert Group(rows,"test",True).n==71 and Group(rows,"dev",True).n==293
    n=len(rows)
    before=np.zeros((n,30))
    after=np.zeros((n,22,30))
    flat=np.zeros((n,5,22,20),bool)
    after[0,0,-1]=201
    after[2,1,-1]=200
    table,qc=summarize(rows,before,after,flat)
    assert table.over200.sum()==1
    assert table[table.over200==1].start_sec.item()==116
    assert qc.nonflat.sum()==n*5*22*20 and qc.worst.min()==22


def test_temporal_anchor_and_bootstrap_ties():
    from scipy.stats import spearmanr
    from scripts.icunet_pair.alignment import samples
    from scripts.icunet_pair.temporal_alignment import trim_reference, rank_estimate
    oz=np.arange(6*30*5).reshape(6,30,5)
    occ=np.arange(6*13*30).reshape(6,13,30)
    keep=np.repeat([True,False,True],2)
    a,b=trim_reference({"oz":oz,"occ":occ},keep,True)
    assert np.array_equal(a,oz[[0,1,4,5],5:25,2])
    assert np.array_equal(b,occ[[0,1,4,5],:,5:25])
    x=np.array([3.,2.,1.,1.,4.])
    y=np.array([2.,2.,4.,5.,1.])
    ids=np.array([[0,1,1,1,4],[0,1,2,3,4],[0,0,2,3,4]])
    w=np.stack([np.bincount(i,minlength=5) for i in ids])/5.
    actual=samples(w,x,y)
    assert np.allclose(actual,[spearmanr(x[i],y[i]).statistic for i in ids])
    empty=rank_estimate("rho",np.nan,samples(w,np.zeros_like(x),y))
    assert empty["rho_valid"]==0 and np.isnan(empty["rho"])


def test_equal_length_time_sections_and_flat_guards():
    import pytest
    from scripts.icunet_pair.position import START, cut, coverage
    x=np.broadcast_to(np.arange(15000),(5,22,15000)).copy()
    for k,offset in START.items():
        y,mask=cut(x,k)
        assert y.shape==(5,22,10000) and not mask.any()
        assert y[4,21,0]==offset*125 and y[0,0,-1]==offset*125+9999
    x[:,:,14500:]=0
    cut(x,"all80")
    with pytest.raises(ValueError, match="flat"):
        cut(x,"last80")
    df=pd.DataFrame(dict(pid=np.arange(1060)//2,fold=np.arange(1060)//2%11,
                         state=np.tile(["ec","eo"],530)))
    flat=np.zeros((1060,2,5,22,20),bool)
    assert coverage(df,flat).expected.sum()==4664000
    flat[0,0,1,2,3]=True
    with pytest.raises(ValueError, match="coverage"):
        coverage(df,flat)


def test_position_direction_and_stable_rank_when_resampled():
    from scripts.icunet_pair.position_stats import compare, dominance
    pop=Population(paired_design(),"test")
    x=np.ones((len(pop.all),13,30))
    x[pop.ec,:,0]+=30
    d=dominance(pop,x,"all120")
    assert np.isclose(d["mean"],1.) and np.isclose(d["largest_abs_fraction"],1./98)
    y=np.ones(pop.n)
    b=np.ones(len(pop.boot.w))
    p=compare(pop,(y,b,y,.7,.7*b,.81),(.7*y,.5*b,.3*y,.3,.3*b,.55))
    assert np.isclose(p["delta_loss"],.3) and np.isclose(p["delta_signed_occ"],.7)
    assert np.isclose(p["delta_auc"],.26) and np.isclose(p["delta_rho"],.4)
