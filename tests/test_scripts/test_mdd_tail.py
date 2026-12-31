"""No patient files, downloads, network, GPU, or classifier training."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from scripts.icunet_pair.protocol import CH,GROUPS,NAMES,order_check,map_channels,group_check
from scripts.mdd_tail import native,steps,bridge,clock_shift,engine,legacy_wave
from scripts.mdd_tail.cohort import Cohort
from scripts.mdd_tail.importance import masses
from scripts.mdd_tail.legacy_fit import matrix
from scripts.mdd_tail.locate import segment
from scripts.mdd_tail.cessation import change
from scripts.mdd_tail.legacy_features import spectral


def test_bdf_signed_boundary_and_common_zero_code():
    v=[-8388608,-32769,-1,0,1,32768,8388607]
    b=b"".join(int(u).to_bytes(3,"little",signed=True) for u in v)
    assert native.i24(b).tolist()==v
    raw=np.tile(np.arange(1000),(32,1)).copy()
    raw[:,-77:]=7777777
    x=raw.astype(float)-7777777
    r=native.Record("",native.EEG+native.EXTRA,500,2,np.ones(32),
        np.full(32,-7777777.),raw,x,np.zeros(1000),0.,"")
    p=bridge.plateau(r)
    assert p["plateau"]==77 and p["strict32"] and p["repeats_elsewhere"]==0
    # A real-valued nonzero endpoint does not qualify just because codes repeat.
    x[0,-1]=10
    assert bridge.plateau(r)["plateau"]==0
    x[0,-1]=0
    raw[-1,-2]+=1
    assert bridge.plateau(r)["plateau"]==0


def test_actual_export_read_and_discontinuity_detection(tmp_path):
    x=np.random.default_rng(111).normal(size=(32,250*12))
    x[0,-57]=16158.325
    obj,err=bridge.roundtrip(x,native.EEG+native.EXTRA,tmp_path,"loop")
    assert err<=max(obj.step)*.501
    p=tmp_path/"loop.edf"
    b=bytearray(p.read_bytes())
    b[256:272],b[272:288]=b[272:288],b[256:272]
    swapped=tmp_path/"swapped.edf"
    swapped.write_bytes(b)
    with pytest.raises(ValueError,match="Layout"):
        native.read(swapped,component=True)
    b=bytearray(p.read_bytes())
    b[b.rindex(b"+11\x14\x14")+2]=ord("0")
    discontinuity=tmp_path/"discontinuity.edf"
    discontinuity.write_bytes(b)
    with pytest.raises(ValueError,match="clock"):
        native.read(discontinuity,component=True)
    with pytest.raises(ValueError,match="changed"):
        native.read(p,expect="not the expected hash")


def test_wave_contract_group_coverage_and_mixed_constants():
    x=np.random.default_rng(155).normal(size=(22,30000))
    assert native.waveform(x,250,CH)["total"]==660
    assert group_check()["resolved"]==4
    assert group_check(native.EEG,GROUPS,("FCz","P7","P8","Oz"))["targets"]==22
    with pytest.raises(ValueError):
        group_check(CH,GROUPS[:-1]+(("M1","M2"),))
    with pytest.raises(ValueError):
        group_check(CH,GROUPS[:-1])
    with pytest.raises(ValueError):
        group_check(CH,GROUPS+(GROUPS[0],))
    with pytest.raises(ValueError):
        map_channels(CH[:-1])
    with pytest.raises(ValueError):
        map_channels(CH+("FP2",))
    with pytest.raises(ValueError):
        order_check([CH[1],CH[0],*CH[2:]])
    x[0,:1000]=0;x[1,1000:2000]=11
    with pytest.raises(ValueError,match="flat"):
        native.waveform(x,250,CH)
    z=native.waveform(x,250,CH,allow_flat=True)
    assert z["valid"]==658 and z["flat_zero"]==z["flat_constant"]==1
    x[0,0]=np.nan
    with pytest.raises(ValueError):
        native.waveform(x,250,CH,allow_flat=True)


def test_distinct_cut_eof_and_threshold_sign():
    x=np.zeros((22,30250));x[0,28999]=500
    x[1,29000]=200
    x[8,29999]=-250
    x[3,30000]=3000
    r={};per=[{"channel":c} for c in CH]
    segment(x,116,120,"cut",per,r,list(range(22)))
    segment(x,-4,0,"eof",per,r,list(range(22)))
    assert r["cut_affected"]==1 and r["cut_peak_ch"]==CH[8]
    assert r["cut_first_s"]==119.996 and r["cut_signed_uv"]==-250
    assert r["eof_peak_s"]==120 and r["eof_peak_ch"]==CH[3]
    assert np.isnan(per[0]["cut_first_s"])


@pytest.mark.parametrize("lag",[211,492,80,354])
def test_locked_time_and_shifted_same_background(lag):
    t=np.arange(121*500)/500
    coeff=np.linspace(-5000,13500,23)
    x=coeff[:,None]+10*np.cos(2*np.pi*11*t)
    x[:,-lag:]=0
    y=steps.process(x)
    fields,fit,dc,_=steps.locked_fit(y[:22])
    assert fields["lag_500"]==lag
    assert fields["explained_before"]>.999
    assert steps.fit_criteria(fields)
    assert np.max(abs(fit-coeff[:22]))<20
    orig=y.copy()
    clean=steps.remove(y,fields,dc)
    assert np.array_equal(orig,y) and abs(clean[:,-1000:]).max()<40
    result=clock_shift.shifted(y,fields,dc)
    from scripts.mdd_tail import dose
    series=dict(zip(dose.TAGS,dose.signals(y[:22]*1e-6,fields,dc),strict=True))
    for tag,k in [("ms16","early"),("ms578","late")]:
        assert np.max(abs(series[tag]*1e6-result[k][:22]))<1e-7
    assert all(np.array_equal(x[:,:112*250],series["full"][:,:112*250]) for x in series.values())
    assert np.array_equal(result["early"][:,:113*250],result["late"][:,:113*250])
    assert np.max(abs(result["early"][:,-1000:]))>np.max(abs(result["late"][:,-1000:]))*4
    if lag in (211,492):
        key="late" if lag==211 else "early"
        assert np.max(abs(result[key]-y[:,:30000]))<1e-7
    unknown={**fields,"explained_before":.1}
    assert np.array_equal(steps.remove(y,unknown,dc),y)
    with pytest.raises(ValueError):
        clock_shift.shifted(y,unknown,dc)


def test_unmatched_cessation_and_sham():
    x=np.random.default_rng(22).normal(size=(22,2000))
    x[:,1600:]=0
    assert change(x,1600,.1)["ratio"]==0
    assert .7<change(x,800,.1)["ratio"]<1.3
    with pytest.raises(ValueError):
        change(x,1950,.1)


def synthetic_paired(n=125*112):
    x=np.random.default_rng(8).normal(size=(22,n))
    a=np.stack([x,.25*x,.75*x,.6*x,.4*x])
    starts=engine.starts(n)
    nw=len(starts)
    d=np.zeros((nw,22,6))
    d[:,:,0]=np.arange(22);d[:,:,2:]=[.6,1,.25,1]
    return dict(ch=CH,banks=engine.PRIMARY,signals=a,oz=x[0],actual=np.ones(22,bool),
                starts=starts,group_ids=np.tile(list(group_check()["groups"]),(nw,1)),
                diag=d,retries=np.empty((0,6)),rms=np.full((nw,4),5.))


def test_new_interventions_validate_all_contributors_and_features():
    z=synthetic_paired()
    assert engine.validate(z)[0].sum()==0
    z["signals"][4,0,:500]=0
    z["signals"][3,0,:500]=z["signals"][0,0,:500]
    z["diag"][0,0,1:]=[1,.01,0,0,0]
    with pytest.raises(ValueError,match="Unexplained"):
        engine.validate(z)
    z["diag"][1,0,4]=0
    assert engine.validate(z)[0].sum()==1
    z["signals"][4,0,:500]=.001
    with pytest.raises(ValueError,match="Unexplained"):
        engine.validate(z)
    z=synthetic_paired()
    z["diag"][2,4,1]=2
    with pytest.raises(ValueError,match="status"):
        engine.validate(z)
    z=synthetic_paired()
    z["group_ids"][1,-1]="skipped"
    with pytest.raises(ValueError,match="group"):
        engine.validate(z)
    z=synthetic_paired()
    z["actual"][0]=False
    with pytest.raises(ValueError):
        engine.validate(z)
    z=synthetic_paired()
    z["retries"]=np.array([[1,7,15,51,.002,51]])
    with pytest.raises(ValueError):
        engine.validate(z)


def test_historical_status_resolution_and_quantization():
    x=np.random.default_rng(14).normal(size=(22,6000))
    y=np.tile(x*.5,(4,1,1))
    d=np.zeros((4,5,2,22));d[:,1]=.3;d[:,3]=.1
    y[1,2,3000:4000]=0
    d[1,0,1,2]=1;d[1,1,1,2]=.02
    with pytest.raises(ValueError,match="Unexplained"):
        legacy_wave.assess(x,y,d,[],250)
    d[1,3,0,2]=0
    _,m=legacy_wave.assess(x,y,d,[],250)
    assert m.sum()==1
    d[3,0,0,1]=2
    with pytest.raises(ValueError):
        legacy_wave.assess(x,y,d,[],250)
    legacy_wave.assess(x,y,d,[(0,3,1,12.,52.,.002,3.)],250)
    d=np.zeros((4,5,10,22));d[:,1]=.3;d[:,3]=.1
    prev=np.tile(np.linspace(0.,1.,30000),(4,22,1))
    prev[0,0,:1000]=0;d[0,3,0,0]=0
    prev[0,2,:1000]=0;d[0,0,0,2]=2
    obs=prev.copy();obs[0,:3,:1000]=0
    rows=legacy_wave.explain_quantization(prev,obs,d,np.full(4,.1))
    assert [r["reason"] for r in rows]==["gated","quantized","numerical"]


def test_profiles_and_power_share():
    v=np.random.default_rng(82).normal(size=(22,1500))
    x=np.stack([v]+[p for _ in range(4) for p in (v,2*v)])
    shares,_=spectral(x)
    assert np.allclose(shares,.8)
    a=np.broadcast_to(np.arange(9)[None,:,None],(2,9,333))
    z=matrix(dict(full_X=a),"full","g0.1_combo")
    assert (z[:,:333]==5).all() and (z[:,333:]==6).all()
    m,_=masses(np.ones_like(z),["s","c"])
    assert m["coh"]==pytest.approx(45/333) and m["activity"]==pytest.approx(22/333)
    assert m["first_bank"]==.5 or np.isclose(m["first_bank"],.5)
    with pytest.raises(ValueError):
        masses(np.ones_like(z),["s","s"])


def test_conditional_clock_auc_and_cluster_gap():
    df=pd.DataFrame(dict(id=range(6),state=["ec"]*6,pid=list("aabcde"),fold=[0]*6,
        diagnosis=[0,0,0,1,1,1],jump_s=[120,120,120.6,120,120,120],cut_max_uv=np.arange(6)+1.))
    pop=Cohort(df,"ec","test")
    p=pop.avg([.7,.9,.1,.5,.6,.7])
    assert pop.n==5
    assert pop.empirical(p)[0]["auc"]==.5
    z=pop.overlap(p)
    assert z["shared_auc"]==0 and z["other_auc"]==1
    assert pop.share(p)[0]["gap"]==pytest.approx(.45-.6)
    assert np.allclose(np.array(pop.gap(p)[1]),pop.boot.w@np.where(pop.y==0,p/.4,-p/.6))


def test_ordering_uses_other_electrodes_and_handles_last_odd_sample():
    from scripts.mdd_tail.ordering import AUDIT, CHOSEN, responses, score
    assert set(AUDIT).isdisjoint(CH) and len(AUDIT)==4
    names,x=responses(17,[1,201,500])
    assert x.shape==(3,12,2000) and not x[0,names.index("causal500_drop")].any()
    i=names.index(CHOSEN)
    for v,lag in zip(x,[1,201,500]):
        data=np.array([2150,-1270,540,970])[:,None]*v[i]
        checks=score(data,v,lag)
        assert checks["core_q"][i]==pytest.approx(1.0)
        assert checks["before_q"][i]==pytest.approx(1.0)
        assert abs(checks["before_q"][names.index("causal500_drop")])<1.e-12
        if lag==1:
            assert np.isnan(checks["after_q"][i])
        else:
            assert checks["after_q"][i]==pytest.approx(1.0)
        with pytest.raises(ValueError):
            score(data[:3],v,lag)
        data[2]=0.
        with pytest.raises(ValueError):
            score(data,v,lag)


def test_aux_clock_and_exclusion_of_a_missing_auxiliary():
    from scripts.mdd_tail.auxiliary import down,fit
    x=(np.arange(-7000,0)<-219).astype(float)
    y=down(np.array([2400,-1350,12000,-6200,312,512])[:,None]*x)
    ans=fit(y,14,np.full(6,.2))
    assert ans["lag"]==219 and ans["aux_supported"] and ans["post_q"]>1-1.e-12
    y[-1]=0.
    with pytest.raises(ValueError):
        fit(y,14,np.full(6,.2))


def test_intervals_include_first_and_last_and_localize_residual():
    from scripts.mdd_tail.intervals import stretches
    from scripts.mdd_tail.residuals import peak
    left,right=stretches([True,False,True,True,False,True])
    assert left.tolist()==[0,2,5] and right.tolist()==[1,4,6]
    x=np.zeros((22,2000))
    x[0,999]=9999.
    x[3,1000]=200.
    x[:12,1998]=201.
    x[4,1999]=-241.
    q=peak(x,4,8)
    assert q["duration_ms"]==8 and q["n_simul"]==12 and q["at_peak"]==1
    assert q["lead"]==CH[4] and q["time"]==7.996 and q["peak_uv"]==-241.


def test_quantization_distinguishes_true_gating_and_rounding(monkeypatch):
    from scripts.mdd_tail import lattice
    v,n=lattice.quantize(np.array([-10.09,0.,.013,34000.4]),1.,0.)
    assert n==1 and v.tolist()==[-10,0,0,34000]
    monkeypatch.setattr(lattice,"WIDTH",24*110)
    x=np.random.default_rng(0).normal(size=(3,9,22,lattice.WIDTH))
    x[:,2,3,:110]=0.
    x[1,2,4,:110]=.017
    _,stats=lattice.validate_early(x)
    pre,const,post,gate,quant=stats
    assert gate[:,2,3,0].all() and not const[:,2,3,0].any() and quant.sum()==1
    assert quant[1,2,4,0] and const[1,2,4,0] and not (post&~pre).any()
    x[0,1,7,220:330]=0.
    with pytest.raises(ValueError):
        lattice.validate_early(x)


def test_exact_nyquist_pair_required_for_quantized_decimation(monkeypatch):
    from scripts.mdd_tail import lattice
    width=24*120
    monkeypatch.setattr(lattice,"WIDTH",width)
    x=np.random.default_rng(4).normal(size=(3,9,22,width))
    x[1,2,13,7*120-20:8*120+20]=np.tile([-.006,.005],80)
    step=np.full((8,10),.011)
    _,m=lattice.validate_early(x,step)
    assert np.argwhere(m[2]&~m[0]).tolist()==[[1,2,13,7]]
    with pytest.raises(ValueError,match="decimation loss"):
        lattice.validate_early(x,step*2)
    with pytest.raises(ValueError,match="decimation loss"):
        lattice.validate_early(x)
    x[[0,1]]=x[[1,0]]
    with pytest.raises(ValueError,match="decimation loss"):
        lattice.validate_early(x,step)


def test_fractional_export_and_annotations(tmp_path):
    from scripts.mdd_tail.fractional import export
    x=np.random.default_rng(0).normal(size=(26,2351))
    obs=export(x,tmp_path/"test.edf")
    assert obs["mark"] and obs["identical_codes"]==26 and obs["pad"]==149
    assert obs["error_lsb"]<=.50001 and obs["valid"]==44
    with pytest.raises(ValueError):
        export(x[:,:2000],tmp_path/"unused.edf")


def test_conditional_negative_control_and_nonoverlap():
    from scripts.mdd_tail import conditional as co
    clock=[30004,30004,30145,30145,30004,30005,30004,30004]
    r=pd.DataFrame(dict(id=list(range(8)),pid=list("abcdefgg"),diagnosis=[0]*4+[1]*4,
        fold=[0]*8,strong=[True]*8,seconds=[121]*8,jump_sample_right=clock,
        jump_s=np.array(clock)/250,lag_500=60500-2*np.array(clock)))
    t=co.table(r)
    val,near=co.diagnosis(t,np.array([.9,.9,.1,.1,.9,.9,.9]),{})
    assert val["ctrl_auc"]==1. and val["actual"]==.75 and val["shared"]==.5
    assert near[0]["control"]==2 and near[0]["mdd"]==2 and near[0]["pairs"]==4
    assert near[1]["mdd"]==1 and near[1]["pairs"]==2
    assert all(u["macro"]==.5 and u["micro"]==.5 for u in near)
    r.loc[7,"jump_s"]=120.5
    with pytest.raises(ValueError):
        co.table(r)


def test_masked_early_layout_quantization_and_pair_features():
    from scripts.mdd_tail import masked
    from scripts.run_tdbrain_ecmad_classifier import _feature_vector, PAIRS
    rng=np.random.default_rng(124)
    v=rng.normal(size=(len(masked.NATIVE),22,24,24))
    y,wide=masked.rounded(v,.015)
    assert wide==0 and abs(v-y).max()<=.0075001
    assert masked.rounded(np.array([-800,0,990]),.015)[1]==2
    info=np.zeros((5,8,22))
    info[3]=1.
    v[2,3,4]=0.
    with pytest.raises(ValueError):
        masked.diagnose(v,v.copy(),info)
    info[3,1,3]=0.
    v[4,3,4]=.02
    q=masked.diagnose(v,v.copy(),info)
    assert q[0,2,3,4] and q[1,2,3,4] and q[0,4,3,4] and not q[1,4,3,4]
    v[1,4,3]=0.
    with pytest.raises(ValueError):
        masked.diagnose(v,v.copy(),info)
    x=rng.normal(size=(22,500))
    assert np.array_equal(masked.feature(x),_feature_vector(x,CH,PAIRS,PAIRS))


def test_masked_fold_roles_and_unequal_visits():
    from scripts.mdd_tail import masked, masked_fit
    u=pd.DataFrame(dict(pid=["u%03d"%i for i in range(493)],diagnosis=np.r_[np.ones(314),np.zeros(179)]))
    u["cv"]=masked.derive_folds(u)
    assert u.cv.eq(0).sum()==99 and u.groupby("pid").cv.nunique().eq(1).all()
    d=pd.concat([u[u.cv==0].iloc[:98],u[u.cv>0].iloc[:390],u[u.cv>0].iloc[:2]],ignore_index=True)
    keep=np.ones((len(d),2),bool);keep[-1,1]=False
    x=np.empty((keep.sum(),len(masked.PRED),333),dtype=np.int8)
    roles,i,w,labels=masked_fit.build(d,dict(usable=keep,X=x))
    assert len(roles)==5 and len(i)==len(labels)==keep.sum()
    assert np.ptp(pd.Series(w).groupby(d.pid.to_numpy()[i]).sum())<1.e-6
    assert all(not set(d.pid.to_numpy()[i[tr]])&set(d.pid.to_numpy()[i[te]]) for tr,te in roles.values())
    for tr,te in roles.values():
        ww=masked_fit.fold_weights(w,tr)
        assert ww.mean()==pytest.approx(1.)
        assert np.ptp(pd.Series(ww).groupby(d.pid.to_numpy()[i[tr]]).sum())<1.e-6
        ww2=w.copy()
        ww2[te]=2*w[te]
        assert np.array_equal(masked_fit.fold_weights(ww2,tr),ww)


def test_old_gradient_time_profiles_equal_subjects_and_banks():
    from scripts.mdd_tail.temporal_archive import collapse,names
    x=np.zeros((3,2,15000),dtype=np.float32)
    x[0,1,:500]=1
    x[1,0,-500:]=-4
    x[2,0,:]=1.
    time,w,tail,all_ch=collapse(x,np.array([0,0,1]),2)
    np.testing.assert_array_equal([w[0,0],w[0,-1]],[250,1000])
    assert w[1].sum()==15000 and time.shape==(2,15000)
    assert tail[0,0]==1000 and all_ch[0,1]==250
    assert names("g0.1_combo")[22]=="coherent:Fp1"
    with pytest.raises(ValueError):
        collapse(x[:,:,:-1],np.array([0,0,1]),2)


def test_signed_clock_assignment_never_confused_with_natural_exposure():
    from scripts.mdd_tail.dose_stats import interventions
    a=np.tile(np.arange(8),(4,1)).astype(float)
    b=interventions(a,np.array([1,0,1,0]))
    np.testing.assert_array_equal(b["mdd_early_control_late"],[2,7,2,7])
    np.testing.assert_array_equal(b["mdd_late_control_early"],[7,2,7,2])
    assert np.array_equal(a,np.tile(np.arange(8),(4,1)))


def test_match_gender_age_length_and_exact_two_sample_caliper():
    from scripts.mdd_tail.support import summarize
    t=pd.DataFrame(dict(supported=[True]*6,visits=[1,1,1,2,1,1],
                    age=[34,36,46,34,33,34],gender=list("aaaaba"),
                    seconds=[121]*5+[120],tick=[30004,30006,30006,30006,30004,30006]))
    p=np.array([.5,.5,.9,.9,.9,.9])
    x=np.arange(len(t))==0
    q=summarize(t,p,x,~x,True)
    assert q["pairs"]==1 and q["macro"]==.5 and np.isnan(q["omit_min"])
    q=summarize(t,p,x,~x,False)
    assert q["pairs"]==2 and q["macro"]==.25
    t.loc[1,"tick"]=30007
    assert summarize(t,p,x,~x,True)["pairs"]==0
    with pytest.raises(ValueError):
        summarize(t,p,x,x,False)


def test_format_rule_does_not_read_cohort_labels():
    from scripts.mdd_tail.technical_groups import assign,ari_of_counts
    d=pd.DataFrame(dict(pid=list("aabcd"),id=range(5),source=["edf"]*4+["bdf"],
      rate=[250]*4+[500],seconds=[121]*5,jump_s=[120.02,120.04,120.06,120.52,np.nan],
      ok=[True]*4+[False]))
    g,q=assign(d)
    assert g.group.tolist()==["early_edf","early_edf","late_edf","bdf"]
    assert q["cut"]==pytest.approx(120.29)
    assert ari_of_counts([[0,10],[6,0]])==1.
    assert ari_of_counts([[2,2],[2,2]])<0
    with pytest.raises(ValueError):
        ari_of_counts([[1,-1],[2,3]])


def test_reverse_interval_ledger_verifies_negative_peak_and_last_sample():
    from scripts.mdd_tail.integrity import runs_to_events
    event = dict(id="a",seconds=120)
    leads = pd.DataFrame({"id":"a","model":True,"channel":CH})
    for tag in ["cut_", "eof_"]:
        event.update({tag+k:v for k,v in dict(peak_sample=29999,peak_s=119.996,
            peak_channel=CH[0],peak_uv=-305.,max_n=1,max_n_gt200=1,peak_n=1,n_any=1,
            first_s=119.996,first_sample=29999,first_leads=CH[0],
            broad20_first_s=np.nan,broad20_first_leads=np.nan).items()})
        leads[tag+"uv"] = [-305.] + [1.]*21
        leads[tag+"peak_s"] = 119.996
        leads[tag+"n200"] = [1] + [0]*21
    x = pd.DataFrame([event])
    runs = pd.DataFrame([dict(id="a", channel=CH[0],first_sample=29999,
        stop_exclusive=30000,start_s=119.996,end_exclusive_s=120.,duration_ms=4,
        peak_s=119.996,peak_uv=-305.,n_over200_at_peak=1)])
    assert runs_to_events(x,leads,runs)==22*2000
    for bad in [runs.assign(stop_exclusive=29999),pd.concat([runs,runs]),
                runs.assign(n_over200_at_peak=2)]:
        with pytest.raises(ValueError):
            runs_to_events(x,leads,bad)
    with pytest.raises(ValueError, match="peak"):
        runs_to_events(x.assign(cut_peak_uv=305.),leads,runs)
    with pytest.raises(ValueError, match="peak"):
        runs_to_events(x.assign(eof_peak_channel=CH[1]),leads,runs)


def test_coverage_record_catches_missing_channel_margins():
    from scripts.mdd_tail.integrity import coverage_record
    d = pd.DataFrame([dict(pid="a",by_channel="0 "+"2 "*21,by_window="21 21",
        valid=42,total=44,min_nonflat=21,whole_flat=1,flat_zero=1,flat_constant=1)])
    c = coverage_record(d,"")
    assert c["windows_with_21"]==2 and c["subjects_with_flat"]==1 and c[CH[0]]==0
    assert c["all_flat_records"]==0 and c[CH[1]]==2
    with pytest.raises(ValueError,match="inventory"):
        coverage_record(d.assign(by_window="22 21"),"")
    with pytest.raises(ValueError,match="inventory"):
        coverage_record(d.assign(by_channel="2 "*22),"")


def test_masked_summary_keeps_population_and_matched_denominators_distinct(monkeypatch):
    from scripts.mdd_tail import masked_stats as report
    ids = np.arange(12)
    y = ids%6 < 2
    late = ids%6 >= 4
    d = pd.DataFrame(dict(state="ec",pid=ids,id=ids,diagnosis=y.astype(int),cv=ids//6,
        strong=True,seconds=121,jump_s=120.016+late*.56,
        jump_sample_right=30004+late*140,lag_500=492-late*280))
    def frozen(path, profile, tag, *args):
        count=np.where(d.cv.to_numpy()==0,5,1)
        prob=count*(.2+.6*y)
        shap=count[:,None]*np.ones((12,333))/333
        values=dict(count=count,p=prob,logit=count,signed=shap,mass=shap)
        return {k:values for k in (report.fit.EXPOSE if tag=="archived" else [tag])}
    monkeypatch.setattr(report,"load_rows",frozen)
    out,_=report.summarize(d,None,{"usable": np.ones((12,1),bool)},"default",
                           None,None,None,None,None)
    assert all(i["n"]==6 and i["control"]==4 and i["auc"]==1 for i in out["metrics"])
    assert all(i["control"]==2 and i["mdd"]==2 and i["pairs"]==4 for i in out["matched"])
    assert len(out["metrics"])==22 and len(out["matched"])==66


def test_rounding_family_band_is_paired_and_constant_safe():
    from scripts.mdd_tail.rounding_readout import simultaneous, protected
    from scripts.icunet_pair.statistics import Bootstrap
    x=np.arange(10)
    w=Bootstrap(x%2,n_boot=300).w
    v=np.column_stack([x,-x,np.ones_like(x)])
    center,lo,hi,active,k=simultaneous(v,w)
    assert active.tolist()==[True,True,False]
    np.testing.assert_allclose(center,[4.5,-4.5,1.])
    assert k>1 and np.isnan(lo[-1]) and hi[0]==pytest.approx(-lo[1])
    m=protected({"wide":np.eye(4,dtype=int)},range(4))
    assert m["fine"].tolist()==[True,False,True,True]
    with pytest.raises(ValueError):
        simultaneous(v,w*.5)
    with pytest.raises(ValueError):
        protected({"wide":-np.eye(4)},range(4))


def test_timing_challenger_includes_all_adjacent_grid_interpolations():
    from scripts.mdd_tail import samplegrid as t
    s=(np.arange(-t.N,0)<-np.arange(97,104)[:,None]).astype(float)
    w=np.array([[.1,.9],[-2.,1.4],[0.,1.],[.5,.5]])
    x=w@s[2:4]
    a,b=t.free_pair(x,s,200)
    assert a[2]==pytest.approx(1) and b[2]<1e-12
    assert t.scores(x,s,200)[0].max()<1
    with pytest.raises(ValueError):
        t.free_pair(x,s[:1],200)
    with pytest.raises(ValueError):
        t.scores(x*0,s,200)


def test_same_subject_family_does_not_count_duplicate_draws_as_independent():
    from scripts.mdd_tail.crossstate import interval_family,difference
    v=np.linspace(-.1,.1,1001)
    first=(.2,.2+v)
    other=(.1,.1+v)
    delta,draws=difference(first,other)
    assert delta==pytest.approx(.1) and np.allclose(draws,.1)
    single=interval_family([({},*first)])[0]
    table=interval_family([({},*first),({},*other),({},delta,draws)])
    assert table[0]["active"]==2 and table[0]["size"]==3
    assert single["critical"]==pytest.approx(table[0]["critical"])
    assert np.isnan(table[-1]["joint_lo"])
    with pytest.raises(ValueError):
        interval_family([({},.1,v*np.nan)])


def test_public_delivery_rejects_record_rows_and_private_members():
    from scripts.mdd_tail.verify_delivery import safe_path,safe_bytes
    safe_bytes("scope/measures.csv",b"state,subjects,auc\nec,42,.5\n")
    for name in ("../notes/x.md","private/events.csv","/tmp/a.csv","./fake.md",
                 "signals/0000.js","private.zip","data\\hidden.csv"):
        with pytest.raises(ValueError):
            safe_path(name)
    for data in (b"subject_id,test\n1201,3",b"label,n\nsub-1234,33",
                 b"state,location\nEO,/home/worker/A"):
        with pytest.raises(ValueError):
            safe_bytes("summary/data.csv",data)
    with pytest.raises(ValueError):
        safe_bytes("report.html",b'<script src="https://example.org/code"></script>')


def test_event_lookup_uses_ledger_order_and_checks_every_peak(tmp_path):
    import json
    from scripts.mdd_tail.viewer import event_index
    from scripts.icunet_pair.protocol import sha
    p=tmp_path/"private"
    p.mkdir()
    r=tmp_path/"localization"
    r.mkdir()
    df=pd.DataFrame(dict(pid=["p","p"],session=["v","v"],state=["eo","ec"],cut_peak_channel=["F7","O2"],
                         cut_peak_uv=[-140.,321.2],strong=[False,True],diagnosis=[1,1],
                         seconds=[121,120],jump_s=[120.58,119.94]))
    df.to_csv(p/"events.csv",index=False)
    (r/"events.json").write_text(json.dumps(dict(source="v1",events=sha(p/"events.csv"))))
    rows=[["p","v","ec",1,120,"O2",321.2,True,1.,0,119.94],
          ["p","v","eo",1,121,"F7",140.,False,.8,0,120.58]]
    def update():
        (p/"catalog.js").write_text("window.catalog="+json.dumps(dict(rows=rows)))
        (p/"signals.json").write_text(json.dumps(dict(source="v1",catalog=sha(p/"catalog.js"))))
    update()
    assert event_index(p)=="window.eventLines=[3,2]\n"
    rows[0][6]+=.01
    update()
    with pytest.raises(ValueError,match="Incorrect event"):
        event_index(p)
    rows[0]=rows[1].copy()
    update()
    with pytest.raises(ValueError,match="Repeated"):
        event_index(p)


@pytest.mark.parametrize("ms",[16,578])
def test_same_background_timing_series_restores_both_extremes(ms):
    from scripts.mdd_tail import dose
    x=np.zeros((len(CH),121*250))
    dc=steps.library()[499-ms//2]
    x[:,-len(dc):]=np.linspace(-4000,4200,len(CH))[:,None]*dc
    fields,_,unit,_=steps.locked_fit(x)
    assert fields["lag_500"]==500-ms//2
    waves=list(dose.signals(x/1.e6,fields,unit))
    assert len(waves)==len(dose.DELAYS)+2 and all(w.shape==(22,30000) for w in waves)
    np.testing.assert_allclose(waves[0],waves[2+dose.DELAYS.index(ms)],atol=1.e-15)
    assert all(np.array_equal(v[:,:113*250],waves[1][:,:113*250]) for v in waves[2:])
    assert not np.allclose(waves[2],waves[-1])
    assert np.max(abs(waves[1]))<1.e-14


def test_masked_full_factorial_keeps_numerical_gating_separate_from_rounding():
    from scripts.mdd_tail import factorial as study
    raw=np.broadcast_to(np.arange(30000,dtype=float),(8,22,30000)).copy()
    model=raw[:,:,::2].copy()
    keep=np.ones(30,bool)
    raw[2,0,:1000]=0
    raw[3,0,:1000]=.001
    raw[7,1,1000:2000]=-.003
    qc=study.validate_signal(raw,model,keep)
    assert qc[0].sum()==3 and qc[3].sum()==2 and qc[4].sum()==1
    coverage=study.coverage(pd.DataFrame(dict(pid=["a"],cv=[2])),
                  dict(qc=qc[None],keep=keep[None]))
    assert coverage.nonflat.sum()==8*22*30*2-3
    assert coverage.zero.sum()==1 and coverage.constant.sum()==2
    assert [study.WAVES[j] for j in study.SELECT]==["encoded","c","encoded_sub","c_sub"]
    model[3,6,1000:1500]=0
    with pytest.raises(ValueError,match="Unexplained flat"):
        study.validate_signal(raw,model,keep)


def test_full_five_fold_derivation_and_same_window_interaction(monkeypatch):
    from scripts.mdd_tail import factorial_fit as fit, factorial_stats as report
    cv=np.repeat(np.arange(6),[98,78,79,77,78,78])
    pid=np.r_[np.arange(488),np.arange(41)]
    positive=pid%6<2
    late=pid%6>=4
    d=pd.DataFrame(dict(state="ec",pid=pid,id=np.arange(len(pid)),diagnosis=positive.astype(int),
             cv=cv[pid],strong=True,seconds=121,jump_s=120.016+late*.56,
             jump_sample_right=30004+late*140,lag_500=492-late*280))
    keep=np.ones((529,30),bool);keep[8:,-1]=False;keep[:35,-2]=False
    rows=fit.design(d,keep)
    assert len(rows["index"])==15314 and len(fit.JOBS)==40
    w=np.bincount(pid[rows["index"]],weights=rows["w"])
    np.testing.assert_allclose(w,w.mean())
    assert len({d.pid[rows["index"][tr]].nunique() for tr,_ in rows["splits"].values()})==3
    def frozen(root,sig,profile,tag,r):
        n=keep.sum(1)
        idx=r["index"]
        repeats=np.where(cv[pid[idx]]==0,5,1)
        result={}
        for k in fit.observed(tag):
            delta=(.03 if k in [report.PG,report.PF] else 0.)*(r["position"]>=27)
            delta+=(.07 if k in [report.PG,report.RG] else 0.)
            prob=.15+.55*positive[idx]+delta
            score=np.log(prob/(1-prob))
            signed=np.bincount(idx,weights=score*repeats)[:,None]*np.ones((1,333))/333
            result[k]=dict(p=prob*repeats,margin=score*repeats,signed=signed,mass=abs(signed))
        return result,repeats
    monkeypatch.setattr(report,"read_folds",frozen)
    t,_=report.analyze(d,dict(keep=keep),None,rows,None,"default")
    assert len(t["metrics"])==14 and len(t["effects"])==20 and len(t["timeline"])==40
    assert all(abs(q["p_interaction"])<1.e-12 for q in t["interactions"])
    assert all(np.isclose(q["d_probability"],.07) for q in t["effects"]
               if q["effect"].startswith("grid_"))
    assert all(q["d_p"]==0 for q in t["timeline"] if q["start"]==0 and q["effect"]=="timing_at_grid")
    assert all(q["auc"]==1 and q["error"]==0 for q in t["metrics"])
    keep[-1,-1]=True
    with pytest.raises(ValueError,match="Invalid full-duration"):
        fit.design(d,keep)
