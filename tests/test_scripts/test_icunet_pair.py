"""Synthetic, waveform-free tests for the paired benchmark gates."""
import copy
import numpy as np
import pytest

from scripts.icunet_pair.protocol import (
    CH, GROUPS, NAMES, NS, TEMPLATE, diagnostic_check, group_check, map_channels,
    order_check, wave_check,
)


def diagnostics():
    return {"window_diagnostics":[dict(
        window_index=i,start_sample=k,
        group_gate_keys=["-".join(g) for g in GROUPS],
        candidate_keys=["-".join(g)+"::"+c for g in GROUPS for c in g],
        candidate_status=[0]*22, candidate_coherence=[.5]*22,
        phase_gate_pass_fraction=[.1]*22, candidate_max_abs_h=[1]*22,
        candidate_fusion_weight=[1]*22, group_max_bin_rms_uv=[5]*4,
        group_coherent_gate_open=[True]*4)
        for i,k in enumerate(range(-1250,NS,1250))]}


def test_projection_contract():
    order_check([TEMPLATE[i] for i in map_channels(TEMPLATE)])
    assert len(NAMES)==len(set(NAMES))==333
    assert group_check()["targets"]==22
    with pytest.raises(ValueError,match="Layout mismatch"):
        order_check([CH[1],CH[0],*CH[2:]])
    with pytest.raises(ValueError,match="Missing"):
        map_channels(CH[:-1])
    with pytest.raises(ValueError,match="Duplicate"):
        map_channels(CH+("FP1",))
    with pytest.raises(ValueError):
        group_check(groups=GROUPS[:-1]+(("P3","BadName"),))
    with pytest.raises(ValueError):
        group_check(groups=GROUPS+(("P3","P3"),))
    with pytest.raises(ValueError):
        group_check(groups=GROUPS[:-1])
    assert group_check(groups=GROUPS[:-1],passthrough=GROUPS[-1])["targets"]==17


def test_wave_and_gate():
    x=np.random.default_rng(4).normal(size=(22,NS))
    assert not wave_check(x,"raw").any()
    x[0,:500]=0
    with pytest.raises(ValueError,match="unexplained"):
        wave_check(x,"raw")
    d=diagnostics()
    for w in d["window_diagnostics"][:2]:
        w["candidate_status"][0]=1
        w["candidate_coherence"][0]=.01
    diagnostic_check(d)
    assert wave_check(x,"coherent",diag=d)[0,0]==1
    assert wave_check(x,"coherent",passthrough=[CH[0]])[0,0]==1
    d["window_diagnostics"][1]["candidate_status"][0]=0
    with pytest.raises(ValueError,match="unexplained"):
        wave_check(x,"coherent",diag=d)
    x[0]=0
    assert wave_check(x,"missing",present=[False]+[True]*21)[0].sum()==30
    x[0,1]=np.inf
    with pytest.raises(ValueError,match="nonfinite"):
        wave_check(x,"raw")
    with pytest.raises(ValueError,match="no usable"):
        wave_check(np.zeros_like(x),"coherent")


@pytest.mark.parametrize("code",[2,3,4,255])
def test_diagnostics_gate(code):
    d=diagnostics()
    d["window_diagnostics"][2]["candidate_status"][17]=code
    with pytest.raises(ValueError,match="Numerical/unresolved"):
        diagnostic_check(d)
    z=copy.deepcopy(d)
    z["window_diagnostics"][0]["candidate_keys"].pop()
    with pytest.raises(ValueError,match="candidate layout"):
        diagnostic_check(z)


def test_icu_template_projection_and_roundtrip():
    from scripts.icunet_pair.separate import before,after,expansion,ic_forward
    from scripts.icunet_pair.source import positions
    mapping=positions()
    assert len(mapping)==8 and all(set(v)<=set(CH) for v in mapping.values())
    mat,zero,idx=expansion(mapping)
    assert np.allclose(mat.sum(1),1) and zero.sum()==22
    assert np.array_equal(mat[idx],np.eye(22))
    assert np.array_equal(zero[idx],np.eye(22))
    x=np.random.default_rng(42).standard_normal((22,30000))
    pre=before(x)
    assert pre.shape==(22,30720)
    rec=after(ic_forward(mat@pre,None)[idx])
    assert rec.shape==(22,NS)
    assert np.max(np.abs(rec-after(pre)))<1e-5
    # The 10 Hz sine should remain in phase, with equal duration and units.
    x=np.sin(np.arange(30000)[None,:]*2*np.pi*10/250)
    target=x[:,::2][:,500:-500]
    got=after(before(x))[:,500:-500]
    assert np.linalg.norm(target-got)/np.linalg.norm(target)<.01


def test_independent_power_calculation_and_column_layout():
    from scripts.icunet_pair.features import powers,profile
    from scipy.signal import welch
    t=np.arange(NS)/125
    x=np.sin(2*np.pi*10*t)[None,:]*2.
    z=powers(x)
    np.testing.assert_allclose(z[0,:,2],2.,atol=1e-12)
    f,y=welch(x,fs=125,nperseg=500,noverlap=0)
    sel=(f>=8)&(f<=13)
    np.testing.assert_allclose(np.trapezoid(y[:,sel],f[sel],axis=-1),z[:,:,2].mean(1))
    arr=x*np.arange(1,23)[:,None]
    feat=profile(arr.astype(np.float32))
    np.testing.assert_allclose(feat[5:198:9],np.var(arr,axis=1),rtol=1e-5)
    assert NAMES[182]=="O1_alpha_power" and NAMES[191]=="O2_alpha_power"


def test_numerical_fallback_is_local_and_logged():
    from scripts.icunet_pair.phases import bounded
    from eeg_bg.decomposition.multi_phase import _wiener_filter
    S=np.zeros((2,2,3),complex)
    S[0,0,:]=[1,10001,1]
    S[1,1,:]=1
    S[0,1,:]=S[1,0,:]=[.1,100,.2]
    orig=_wiener_filter(S,0)
    out,logs=bounded(orig,S,0,np.ones_like(orig),50.)
    assert [l[0] for l in logs]==[1] and logs[0][1]>50 and logs[0][-1]<=50
    np.testing.assert_array_equal(out[:,[0,2]],orig[:,[0,2]])
    mask=np.array([[1,0,1]])
    out,logs=bounded(orig,S,0,mask,50.)
    np.testing.assert_array_equal(out,orig*mask)
    assert logs==[]
    with pytest.raises(ValueError,match="Nonfinite"):
        bounded(orig*np.nan,S,0,mask,50.)


def synthetic_visits():
    import pandas as pd
    return pd.DataFrame([dict(pid=f"p{i}",pair=f"p{i}_{v}",state=s,fold=i%11,diagnosis=i%2)
                         for i in range(143) for v in range(1+(i%3==0)) for s in ("ec","eo")])


def test_paired_training_and_relabeling():
    from scripts.icunet_pair.design import indices
    from scripts.icunet_pair.train import permuted_labels
    df=synthetic_visits()
    tr,te,bg,y,other=indices(df,3,"state")
    ta,tb,bc,lab,oe=indices(df,3,"ec")
    assert len(bg)==100 and len(bc)==50 and np.isin(bc,bg).all() and len(set(df.pid[bg]))==50
    assert np.array_equal(y[te],df.state[te].eq("ec"))
    assert other is None and not set(df.pid[tr])&set(df.pid[te])
    assert not (df.fold[np.r_[tr,te]]==0).any()
    assert not (df.fold[indices(df,0,"eo")[0]]==0).any()
    assert np.array_equal(df.pair[tb],df.pair[oe]) and np.array_equal(lab[tb],lab[oe])
    assert set(tb)|set(oe)==set(te) and set(ta)<=set(tr)
    y1=permuted_labels(df,1)
    assert 0.25<np.mean(y!=y1)<.75
    assert np.array_equal(y1,permuted_labels(df,1))
    assert df.assign(flip=y^y1).groupby("pid").flip.nunique().eq(1).all()
    assert df.assign(lab=y1).groupby("pair").lab.sum().eq(1).all()
    df.loc[0,"fold"]=3
    with pytest.raises(ValueError,match="Subject leakage"):
        indices(df,3,"ec")


def test_ablations_and_duplicated_bank():
    from scripts.icunet_pair.design import MASKS,names_for,predictors
    from scripts.icunet_pair.train import jobs,layout
    assert list(np.flatnonzero(MASKS["no_occ_alpha"]))==[182,191]
    assert MASKS["no_post_alpha"].sum()==MASKS["no_front_alpha"].sum()==11
    assert (np.array(names_for("ic"))[layout("ic","swap")][0]).startswith("ic_r/")
    assert len(layout("g01","no_post_alpha"))==644
    assert [len(set(jobs(k))) for k in ("dev","test","null")]==[1430,143,1393]
    x=np.arange(666).reshape(2,-1)
    assert np.array_equal(predictors({"half":x},"half"),np.tile(x,2))


def test_subject_bootstrap_reproduces_direct_resampling_with_ties():
    from scripts.icunet_pair.statistics import Bootstrap,holm,reduce_mean,paired_p
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    y=np.array([1,1,0,1,0,0,1,0])
    x=np.array([.1,.2,.2,.5,.6,.8,.1,.5])
    z=np.array([.4,.1,.2,.1,.4,.9,.7,.8])
    pop=Bootstrap(y,50)
    assert pop.w.shape==(50,len(y)) and np.allclose(pop.w@y,.5)
    a,b=pop.auc(np.c_[x,z])
    assert a==roc_auc_score(np.r_[y*0+1,y*0],np.r_[x,z])
    r=[]
    for w,s,d in zip(pop.w,b,pop.auc(x)[1]):
        ii=np.repeat(np.arange(len(y)),np.rint(w*len(y)).astype(int))
        assert np.isclose(roc_auc_score(y[ii],x[ii]),d)
        assert np.isclose(roc_auc_score(np.r_[y*0+1,y*0],np.r_[x[ii],z[ii]]),s)
        if np.ptp(x[ii]) and np.ptp(z[ii]):
            r.append(spearmanr(x[ii],z[ii]).statistic)
    got=pop.rho("r",x,z)
    np.testing.assert_allclose([got["r_lo"],got["r_hi"]],np.quantile(r,[.025,.975]))
    assert paired_p(np.zeros(15))==1
    assert np.allclose(holm([.01,.001,.9,.04]),[.03,.004,.9,.08])
    np.testing.assert_allclose(reduce_mean([1,2,3,6],np.array([0,1,1,1]),2),[1,11/3])


def test_coverage_aggregation_and_session_counts():
    from scripts.icunet_pair.quality import coverage_rows
    from scripts.icunet_pair.protocol import ALL
    from scripts.icunet_pair.study import trajectory_corr
    df=synthetic_visits()
    n=len(df)
    x=np.zeros((n,len(ALL),22,30),np.uint8)
    x[0,6,0,1]=1
    s=np.zeros((n,4,13,22),np.uint8)
    s[0,1,0,4]=1
    cov,grp=coverage_rows(df,x,s)
    choose=(cov.split=="test")&(cov.state=="ec")&(cov.bank==ALL[6])
    assert cov[choose].iloc[0].worst_window==21 and cov[choose].iloc[0].zero==1
    assert cov[cov.split=="dev"].worst_window.eq(22).all()
    assert grp[grp.split=="all"].query('state=="all"').below.sum()==1
    assert trajectory_corr(np.array([1,3,4]),np.array([-1,-3,-4]))==-1


def test_signed_shap_pairing_and_nulls():
    from scripts.icunet_pair.study import Population
    from scripts.icunet_pair.attribution import signed_units,positive_prob
    from scripts.icunet_pair.analysis import verify_first
    import pandas as pd
    df=pd.DataFrame([dict(pid=f"p{i:03d}",fold=0,session=f"s{j}",state=s,
                          pair=f"p{i:03d}s{j}",diagnosis=i%2)
                     for i in range(98) for j in range(1+(i==0)) for s in ("ec","eo")])
    pop=Population(df,"test")
    y=df.state.eq("ec").to_numpy(np.int8)
    y[-2:]=1-y[-2:]
    p=np.tile([.8,.1],len(y)//2)
    phi=np.c_[p,p*.5]
    phi[2:4]=0
    z=dict(phi=phi,y=y,margin=phi.sum(1)+1.7,p=p)
    signed,absolute=signed_units(pop,z,"state")
    np.testing.assert_allclose(signed[[0,1,-1],0],[.35,.7,-.7])
    np.testing.assert_allclose(absolute[[0,1,-1],0],[.225,.45,.45])
    np.testing.assert_allclose(positive_prob(pop,z,"state")[-1],[.1,.8])
    z["margin"][4]=2.
    with pytest.raises(ValueError,match="Contrast"):
        signed_units(pop,z,"state")
    assert callable(verify_first)


def test_controlled_probe_geometry():
    from scripts.icunet_pair.probe_signals import increment,PROBES
    a,b,c,d=[increment(kind,12) for kind in PROBES]
    assert a.shape==(len(CH),30000) and a.shape==d.shape
    assert np.allclose(a[-2],a[-1]) and np.allclose(a[-2],c[-2])
    assert np.allclose(a[CH.index("Pz")],a[-1]*.7)
    assert np.allclose(np.sqrt(np.mean(a[-1]**2)),5)
    assert np.allclose(np.sqrt(np.mean(b[-1]**2)),5)
    assert np.allclose(a[:17],0) and np.allclose(c[:-2],0) and np.allclose(c[-1],0)
    assert np.allclose(d[:1],d[1:2]) and np.allclose(d[7:],0) and 74.8<d.max()<=75
    assert [np.argmax(abs(np.fft.rfft(z[-1])))/120 for z in (a,b)]==[10,6]
    assert not np.allclose(increment("focal10",13),c)
    with pytest.raises(ValueError,match="probe"):
        increment("other",5)


def test_projected_perturbation_response():
    from scripts.icunet_pair.probe_features import response
    from scripts.icunet_pair.probe_analysis import describe
    from scripts.icunet_pair.statistics import Bootstrap
    q=np.zeros((22,100))
    q[0]=np.arange(100)
    extra=np.roll(q,shift=1,axis=0)
    x=np.stack([q,.5*q,.5*q,1.3*q+extra,-.3*q-extra])
    res=response(x,np.zeros_like(x),q,1)
    neg=response(-x,np.zeros_like(x),q,-1)
    np.testing.assert_array_equal(res,neg)
    np.testing.assert_allclose(res[:,0],[1,.5,.5,1.3,-.3])
    np.testing.assert_allclose(res[:,1],[0,0,0,1,1],atol=1e-12)
    np.testing.assert_allclose(res[:,2],[0,0,0,1,1],atol=1e-12)
    with pytest.raises(ValueError,match="Unbalanced"):
        response(x*2,np.zeros_like(x),q,1)
    with pytest.raises(ValueError,match="Unbalanced"):
        response(-x,np.zeros_like(x),q,1)
    a,b=[],[]
    describe(Bootstrap([0,1,0],10),"raw","signal",dict(gain=np.arange(24)),a,b)
    assert a[0]["gain"]==8.5 and b[0]["gain"]==-2
    assert len(a)==4 and len(b)==3


def test_all_banks_periods_and_independent_cross_spectrum():
    from scripts.icunet_pair.protocol import ALL,BANKS
    from scripts.icunet_pair.features import physiology
    from scripts.icunet_pair.periods import reference
    x=np.zeros((len(ALL),22,NS),np.float32)
    x[0]=np.random.default_rng(9).normal(size=(22,NS))
    for j,(l,r) in enumerate(BANKS.values()):
        x[ALL.index(l)]=x[0]*(.25*(j+1))
        x[ALL.index(r)]=x[0]-x[ALL.index(l)]
    oz=x[0,-1].copy()
    z=physiology(dict(signals=x,oz=oz,eog=np.empty((0,NS))))
    p,c,a,o,f,keep=reference(x,oz)
    assert p.shape==z["occ"].shape==(13,30)
    for left,right in [(p,z["occ"]),(a,z["absolute"]),(o,z["oz"]),(f,z["frontal"])]:
        np.testing.assert_allclose(left,right,rtol=1e-10,atol=1e-12)
    for i,(l,r) in enumerate(BANKS.values()):
        np.testing.assert_allclose(p[ALL.index(l)]+p[ALL.index(r)]+c[i],p[0],rtol=1e-6)
    assert (c[-1]<0).all() and (c[0]>0).all() and keep.all()
