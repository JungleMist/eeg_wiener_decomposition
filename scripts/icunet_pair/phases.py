"""Diagnostic companion to decomposition.multi_phase for a complete partition.

Each of these four groups is disjoint. A target therefore has either one
candidate of weight one or no candidate. Keep all status, pass and scale
fields so that a silent output cannot be mistaken for a valid solution.
"""
from __future__ import annotations
import numpy as np

from eeg_bg.decomposition.multi_phase import _wiener_filter
from eeg_bg.decomposition.phase_gate import phase_gate_weights, phase_gate_pass_fraction
from eeg_bg.decomposition.wiener import (
    _max_target_ref_coherence, apply_wiener_filter, build_frequency_masks,
    estimate_cross_psd, group_max_bin_rms_uv, resolve_channel_groups,
)
from .protocol import CH, GROUPS, HZ, WIN, NS, ECMAD, PHASES, require, group_check, order_check


def bounded(base,S,i,mask,limit):
    """For a flagged bin only, retry the same normal equations with stronger loading.

    All other frequencies retain their bitwise original coefficients. The full
    1e-4 filter is the input. Never clip a coefficient or promote a failed solve.
    Returns the original peak and final loading for every affected bin.
    """
    h=base*mask
    before=np.abs(h).max(axis=0)
    require(np.isfinite(before).all(), "Nonfinite original solve")
    bad=before>limit
    if not np.any(bad):
        return h,[]
    first=np.flatnonzero(bad)
    load=np.full(len(bad),1e-4)
    for factor in (1e-3,1e-2,1e-1,1.,10.,100.,1000.):
        redo=_wiener_filter(S[:,:,bad],i,factor)
        h[:,bad]=redo*mask[:,bad]
        load[bad]=factor
        bad=np.max(abs(h),axis=0)>limit
        if not bad.any():
            break
    require(not bad.any() and np.isfinite(h).all(),"Unresolved unstable solve")
    return h,[(int(j),float(before[j]),float(load[j]),float(np.max(abs(h[:,j])))) for j in first]


def batched(raw):
    g=group_check()
    order_check([ch for group in GROUPS for ch in group])
    cfg=ECMAD["wiener"]
    require(not cfg["coherent_gate_enabled"] and cfg["protected_band_hz"] is None,
            "Batched diagnostic path requires unprotected band and no power gate")
    targets=resolve_channel_groups(list(CH),GROUPS)
    require(len(targets)==g["planned"] and sum(len(i) for _,i in targets)==len(CH),
            "Use disjoint groups covering all channels")
    n=WIN*HZ
    pad=n//2
    x=np.pad(raw.astype(float)*1e-6, ((0,0),(pad,pad)),mode="reflect")
    taper=np.hanning(n+2)[1:-1]
    denom=np.zeros(x.shape[-1])
    num={name:np.zeros_like(x) for name in PHASES}
    diagnostics={name:{"window_diagnostics":[]} for name in PHASES}
    nseg=cfg["nperseg"]
    retries=[]
    for w,start in enumerate(range(0,NS+1,pad)):
        epoch=x[:,start:start+n]*1e6
        spec={name:epoch.copy() for name in PHASES}
        res={name:dict(window_index=w,start_sample=start-pad,group_gate_keys=[],
                       candidate_keys=[],group_max_bin_rms_uv=[],group_coherent_gate_open=[],
                       candidate_status=[],candidate_coherence=[],candidate_max_abs_h=[],
                       phase_gate_pass_fraction=[],candidate_fusion_weight=[]) for name in PHASES}
        for group, idx in targets:
            name="-".join(group)
            part=epoch[idx]
            freq,S=estimate_cross_psd(part,HZ,nseg)
            _,mask=build_frequency_masks(freq,cfg["freq_band"],None)
            rms=group_max_bin_rms_uv(S,freq,mask)
            for d in res.values():
                d["group_gate_keys"].append(name)
                d["group_max_bin_rms_uv"].append(rms)
                d["group_coherent_gate_open"].append(True)
            for i,c in enumerate(idx):
                score=_max_target_ref_coherence(part,i,HZ,nseg,mask)
                skip=score<cfg["coherence_threshold"]
                base=None if skip else _wiener_filter(S,i)
                for k,phase in PHASES.items():
                    d=res[k]
                    d["candidate_keys"].append(name+"::"+CH[c])
                    d["candidate_coherence"].append(score)
                    d["candidate_status"].append(int(skip))
                    d["candidate_fusion_weight"].append(0. if skip else 1.)
                    if skip:
                        d["candidate_max_abs_h"].append(0.)
                        d["phase_gate_pass_fraction"].append(0.)
                        continue
                    h,changes=bounded(base,S,i,phase_gate_weights(S,i,phase),
                                      cfg["filter_magnitude_threshold"])
                    for j,m0,load,m1 in changes:
                        retries.append([phase,w,c,float(freq[j]),m0,load,m1])
                    mx=float(np.abs(h).max())
                    require(mx<=cfg["filter_magnitude_threshold"],
                            f"Unstable solve {k} window={w} {CH[c]} max_abs_h={mx}")
                    d["candidate_max_abs_h"].append(mx)
                    d["phase_gate_pass_fraction"].append(phase_gate_pass_fraction(S,i,phase,mask))
                    _,pred=apply_wiener_filter(part,h,i,n,sfreq=HZ,protected_band_hz=None)
                    spec[k][c]-=pred
        for k in PHASES:
            diagnostics[k]["window_diagnostics"].append(res[k])
            num[k][:,start:start+n]+=spec[k]*1e-6*taper
        denom[start:start+n]+=taper
    require((denom>0).all(),"Missing overlap support")
    return {k:((num[k][:,pad:-pad]/denom[None,pad:-pad])*1e6).astype(np.float32)
            for k in PHASES},diagnostics,np.asarray(retries,dtype=float).reshape(-1,7)
