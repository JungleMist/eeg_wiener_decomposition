"""Recover the numerical transformation used by the 12 s historical files.

Full precision reconstruction is compared with the stored candidate arrays
and with *both* EDF banks before any experiments use the newly built data.
Only the independently regenerated, numerically stable banks are eligible.
"""
from __future__ import annotations
import numpy as np
from scripts.icunet_pair.protocol import CH,GROUPS,require,order_check,group_check
from scripts.icunet_pair.phases import bounded
from eeg_bg.decomposition.wiener import (
    _max_target_ref_coherence,apply_wiener_filter,build_frequency_masks,
    estimate_cross_psd,resolve_channel_groups)
from eeg_bg.decomposition.phase_gate import phase_gate_weights,phase_gate_pass_fraction
from eeg_bg.decomposition.multi_phase import _wiener_filter
from .archive import PHASES

FS=250
EPOCH=12*FS
NSEG=3*FS
HALF=NSEG//2
RAMP=.5*(1-np.cos(np.linspace(0,np.pi,HALF)))
GATES=np.array([float(k[1:]) for k in PHASES])
LIM=50.
ARMS={"full":(0,120),"remove":(0,120),"prefix":(0,108),"suffix":(12,120)}
BANKS=("raw",)+tuple(k+"_"+s for k in PHASES for s in ("specific","coherent"))
CONDITIONS={"raw":(0,)}
for i,k in enumerate(PHASES):
    CONDITIONS[k+"_specific"]=(2*i+1,)
    CONDITIONS[k+"_coherent"]=(2*i+2,)
    CONDITIONS[k+"_combo"]=(2*i+1,2*i+2)


def block(a):
    """A 13.5 or 15 s extended epoch in volts, as in the EDF builder."""
    require(a.shape in ((22,EPOCH+HALF),(22,EPOCH+2*HALF)) and np.isfinite(a).all(),
            "Invalid native extended epoch")
    order_check([c for g in GROUPS for c in g])
    cfg=group_check()
    groups=resolve_channel_groups(list(CH),GROUPS)
    orig=np.zeros((4,22,a.shape[-1]))
    solved=np.zeros_like(orig)
    diag=np.full((4,5,22),np.nan)
    actual=[];retries=[]
    for group,index in groups:
        order_check([CH[c] for c in index],group)
        actual.append("-".join(group))
        part=a[index]
        freq,S=estimate_cross_psd(part,FS,NSEG)
        _,mask=build_frequency_masks(freq,(.5,45.),None)
        for i,c in enumerate(index):
            score=_max_target_ref_coherence(part,i,FS,NSEG,mask)
            if score<.15:
                diag[:,:,c]=[1,score,0.,0.,0.]
                continue
            base=_wiener_filter(S,i)
            for j,g in enumerate(GATES):
                allowance=phase_gate_weights(S,i,g)
                frac=phase_gate_pass_fraction(S,i,g,mask)
                h,changes=bounded(base,S,i,allowance,LIM)
                raw_peak=float(abs(base*allowance).max())
                diag[j,:,c]=[2 if changes else 0,score,raw_peak,frac,0 if changes else 1]
                _,v=apply_wiener_filter(part,h,i,a.shape[-1],sfreq=FS,protected_band_hz=None)
                require(abs(h).max()<=LIM and np.isfinite(v).all(),"Unresolved instability")
                solved[j,c]=v
                if not changes:
                    orig[j,c]=v
                for k,u,w,b in changes:
                    retries.append((j,c,float(freq[k]),u,w,b))
    require(actual==list(cfg["groups"]) and np.isfinite(diag).all(),"Incomplete groups or diagnostics")
    return orig,solved,diag,retries


def combine(blocks,which):
    n=len(blocks)
    y=np.zeros((4,22,n*EPOCH))
    for i,b in enumerate(blocks):
        start=i*EPOCH
        left=0 if i==0 else HALF
        cur=b[which][:,:,left:left+EPOCH]
        y[:,:,start:start+EPOCH]=cur
        if i>0:
            prev=blocks[i-1][which][:,:,-HALF:]
            y[:,:,start:start+HALF]=prev*(1-RAMP)+cur[:,:,:HALF]*RAMP
    return y


def generate(x,x_fixed=None):
    """Reuse only windows with exactly identical native sample boundaries."""
    require(x.shape==(22,30000) and np.isfinite(x).all(),"Legacy input in volts")
    if x_fixed is not None:
        require(np.array_equal(x[:,:112*FS],x_fixed[:,:112*FS]),"Unexpected intervention horizon")
    cache={}
    for tag,(a,b) in ARMS.items():
        if tag!="full" and x_fixed is None:
            break
        src=x_fixed if tag=="remove" else x
        results=[];retry=[]
        for i,start in enumerate(range(a*FS,b*FS,EPOCH)):
            lo=max(a*FS,start-HALF);hi=min(b*FS,start+EPOCH+HALF)
            key=(lo,hi,tag=="remove" and hi>112*FS)
            if key not in cache:
                cache[key]=block(src[:,lo:hi])
            saved=cache[key]
            results.append(saved)
            for j,c,hz,u,w,r in saved[3]:
                retry.append((i,j,c,hz,u,w,r))
        y=combine(results,1)
        diagnostics=np.stack([o[2] for o in results],axis=2)
        base=src[:,a*FS:b*FS]
        gates=diagnostics.copy()
        for i,j,c,hz,u,w,r in retry:
            require(u>LIM and r<=LIM and w>1e-4 and diagnostics[j,0,i,c]==2,
                    "Unexpected retry")
            gates[j,0,i,c]=0;gates[j,4,i,c]=1.
        require(np.isin(gates[:,0],[0,1]).all(),"Unresolved candidate status")
        yield tag,base,y,diagnostics,retry,(combine(results,0) if tag=="full" else None)


def assess(x,y,diag,retries,rate):
    """Require every contributing window to explain a pre-transform flat channel."""
    n=x.shape[1]
    require(y.shape==(4,22,n) and n%(rate*12)==0 and np.isfinite(x).all() and np.isfinite(y).all(),
            "Invalid historical-length signals")
    epochs=n//(rate*12)
    require(diag.shape==(4,5,epochs,22) and np.isfinite(diag).all(),"Unknown diagnostics")
    st=diag[:,0].copy()
    for k,j,c,h,u,v,w in retries:
        require(diag[j,0,k,c]==2 and u>50 and v>1e-4 and w<=50,"Unresolved retry")
        st[j,k,c]=0
    require(np.isin(st,[0,1]).all() and np.array_equal(st==1,diag[:,1]<.15),"Gate/solve mismatch")
    data=np.concatenate((x[None],np.stack((x[None]-y,y),axis=1).reshape(8,22,n)))
    mask=np.ptp(data.reshape(9,22,-1,4*rate),axis=-1)==0
    require((~mask).any(axis=(1,2)).all(),"All signals flat")
    for bank,c,w in np.argwhere(mask):
        ids=[w//3-1,w//3] if w>0 and w%3==0 else [w//3]
        j=bank//2-1
        require(bank in (2,4,6,8) and data[bank,c,w*4*rate]==0 and
                ((st[j,ids,c]==1)|(diag[j,3,ids,c]==0)).all(),
                f"Unexplained zero: bank={BANKS[bank]} window={w} channel={CH[c]}")
    return data,mask


def explain_quantization(previous,decoded,diag,step):
    """Classify constant 4 s decoded C windows using actual unrounded values."""
    obs=decoded.reshape(4,22,30,1000)
    hi=previous.reshape(4,22,30,1000)
    result=[]
    for j,c,w in np.argwhere(np.ptp(obs,-1)==0):
        t=hi[j,c,w]
        ids=[w//3-1,w//3] if w>0 and w%3==0 else [w//3]
        status=diag[j,0,ids,c]
        fr=diag[j,3,ids,c]
        if (status==2).any():
            why="numerical"
        elif np.ptp(t)>0 and abs(t-obs[j,c,w]).max()<=.5002*step[j]+1e-7:
            why="quantized"
        elif np.all(t==0) and ((status==1)|((status==0)&(fr==0))).all():
            why="gated"
        else:
            why="unresolved"
        result.append(dict(phase=PHASES[j],channel=CH[c],index4=w,reason=why,hi_ptp_uv=np.ptp(t),
                           step_uv=step[j],decoded_constant_uv=obs[j,c,w,0]))
    return result
