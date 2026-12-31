"""Same g=0.1 ECMAD as the paired study with an explicit final window for arbitrary length.

The 20 s window, 50% hop and final right-aligned window follow
eeg_bg.preprocessing.continuous. The original paired implementation only used
120 s. Every new 120 s reference is validated against its archived arrays.
"""
from __future__ import annotations
import numpy as np

from eeg_bg.decomposition.wiener import (_max_target_ref_coherence,apply_wiener_filter,
       build_frequency_masks,estimate_cross_psd,group_max_bin_rms_uv,resolve_channel_groups)
from eeg_bg.decomposition.multi_phase import _wiener_filter
from eeg_bg.decomposition.phase_gate import phase_gate_weights,phase_gate_pass_fraction
from scripts.icunet_pair.phases import bounded
from scripts.icunet_pair.protocol import (CH,HZ,WIN,ECMAD,GROUPS,PHASES,STEP,OK,BELOW,
                                         group_check,require,order_check)
from scripts.icunet_pair.design import PRIMARY
from scripts.icunet_pair.separate import after,before,ic_forward
from .native import waveform

L=WIN*HZ
H=L//2
G=PHASES["g01"]
CFG=ECMAD["wiener"]


def starts(n):
    grid=list(range(0,n+1,H))
    if grid[-1]!=n:
        grid.append(n)
    return np.asarray(grid)-H


def decompose(raw):
    """Take a single disjoint partition, preserve actual group and candidate order."""
    waveform(raw,HZ,CH)
    require(not CFG["coherent_gate_enabled"] and CFG["protected_band_hz"] is None,
            "Unexpected coherent gate or protected band")
    config=group_check()
    groups=resolve_channel_groups(list(CH),GROUPS)
    order_check([CH[c] for _,idx in groups for c in idx])
    require(len(groups)==config["resolved"]==config["planned"] and config["targets"]==22,
            "Unexpected partition")
    n=raw.shape[-1]
    padded=np.pad(raw.astype(float)*1e-6,((0,0),(H,H)),mode="reflect")
    w=np.hanning(L+2)[1:-1]
    out=np.zeros_like(padded)
    den=np.zeros(padded.shape[1])
    diag=[];retried=[];group_ids=[];rms=[]
    nseg=CFG["nperseg"]
    for k,a in enumerate(starts(n)):
        sl=slice(a+H,a+H+L)
        epoch=padded[:,sl]*1e6
        spec=epoch.copy()
        window=[];actual=[];levels=[]
        for group,index in groups:
            order_check([CH[i] for i in index],group)
            actual.append("-".join(group))
            part=epoch[index]
            freq,S=estimate_cross_psd(part,HZ,nseg)
            _,mask=build_frequency_masks(freq,CFG["freq_band"],None)
            levels.append(group_max_bin_rms_uv(S,freq,mask))
            for i,c in enumerate(index):
                score=_max_target_ref_coherence(part,i,HZ,nseg,mask)
                if score<CFG["coherence_threshold"]:
                    window.append([c,BELOW,score,0.,0.,0.])
                    continue
                base=_wiener_filter(S,i)
                h,changes=bounded(base,S,i,phase_gate_weights(S,i,G),CFG["filter_magnitude_threshold"])
                for j,u,v,q in changes:
                    retried.append((k,c,freq[j],u,v,q))
                frac=phase_gate_pass_fraction(S,i,G,mask)
                _,pred=apply_wiener_filter(part,h,i,L,sfreq=HZ,protected_band_hz=None)
                spec[c]-=pred
                window.append([c,OK,score,float(np.max(abs(h))),frac,1.])
        diag.append(window);group_ids.append(actual);rms.append(levels)
        out[:,sl]+=spec*1e-6*w
        den[sl]+=w
    require(np.all(den>0),"Gap in overlapping inputs")
    signal=(out[:,H:-H]/den[None,H:-H]*1e6).astype(np.float32)
    return signal,dict(diag=np.asarray(diag),starts=starts(n),group_ids=np.asarray(group_ids),
                       rms=np.asarray(rms),retries=np.asarray(retried,dtype=float).reshape(-1,6))


def validate(pack):
    """Recompute masks from actual pre-feature waveforms. Reject undiagnosed zeroes."""
    order_check(pack["ch"])
    order_check(pack["banks"],PRIMARY)
    x=pack["signals"]
    n=x.shape[-1]
    require(n%STEP==0 and x.shape==(len(PRIMARY),22,n) and np.isfinite(x).all() and
            np.array_equal(pack["actual"],np.ones(len(CH),bool)),"Bad signal or missing channel")
    require(pack["oz"].shape==(n,) and np.isfinite(pack["oz"]).all() and np.ptp(pack["oz"])>0,
            "Missing Oz")
    ss=starts(n);nw=len(ss)
    group_ids=list(group_check()["groups"])
    require(np.array_equal(pack["starts"],ss) and
            np.array_equal(pack["group_ids"],np.tile(group_ids,(nw,1))) and
            pack["rms"].shape==(nw,len(group_ids)) and np.isfinite(pack["rms"]).all(),
            "Omitted window or unresolved group")
    d=pack["diag"]
    require(d.shape==(nw,22,6) and np.isfinite(d).all() and np.array_equal(d[:,:,0],np.tile(np.arange(22),(nw,1))),
            "Candidate layout or finite check failed")
    st=d[:,:,1];frac=d[:,:,4]
    require(np.isin(st,[OK,BELOW]).all() and np.array_equal(st==BELOW,d[:,:,2]<CFG["coherence_threshold"]) and
            np.array_equal(d[:,:,5],(st==OK).astype(float)) and (d[:,:,3]<=CFG["filter_magnitude_threshold"]).all()
            and (frac>=0).all() and (frac<=1).all(),"Invalid status, numerical exception or gate")
    v=pack["retries"]
    require(v.ndim==2 and v.shape[1]==6 and np.isfinite(v).all() and (v[:,3]>50).all()
            and (v[:,4]>1e-4).all() and (v[:,5]<=50).all(),"Unresolved numerical retry")
    z=x.reshape(len(PRIMARY),len(CH),-1,STEP)
    flat=np.ptp(z,axis=-1)==0
    require((~flat).any((1,2)).all(),"Empty bank")
    for b,c,j in np.argwhere(flat):
        ix=(ss<(j+1)*STEP)&(ss+L>j*STEP)
        require(PRIMARY[b]=="g01_c" and z[b,c,j,0]==0 and ix.any() and
                np.all((st[ix,c]==BELOW)|((st[ix,c]==OK)&(frac[ix,c]==0))),
                f"Unexplained constant {PRIMARY[b]} {CH[c]} window {j}")
    err=max(np.linalg.norm(x[a].astype(float)+x[b]-x[0])/np.linalg.norm(x[0]) for a,b in ((1,2),(3,4)))
    require(err<2.e-5,"Reconstruction failure")
    return flat,float(err)


def pipeline(source,net,mapping):
    """22 actual model electrodes followed by a held-out, measured Oz."""
    require(source.shape[0]==23 and source.shape[1]%1000==0,"Wrong raw time/channel layout")
    waveform(source[:22],250,CH)
    pre=before(source)
    filtered=after(pre)
    raw=filtered[:22]
    waveform(raw,HZ,CH)
    padded=mapping[0]@pre[:22]
    require(np.array_equal(padded[mapping[2]],pre[:22]),"IC-U-Net montage mismatch")
    u=after(ic_forward(padded,net)[mapping[2]])
    spec,dd=decompose(raw)
    pack=dict(signals=np.stack([raw,u,raw-u,spec,raw-spec]),oz=filtered[22],
              ch=np.array(CH),banks=np.array(PRIMARY),actual=np.ones(len(CH),bool),**dd)
    validate(pack)
    return pack
