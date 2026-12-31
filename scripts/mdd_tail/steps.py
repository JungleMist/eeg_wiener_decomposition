"""A falsifiable hypothesis for the terminal transient, independent of diagnosis.

Time is always aligned to file sample zero. Only the high-slope core is used to
locate and estimate each step. Validation excludes a wider core (+/-100 ms).
Unit step response is generated without fitting a filter to any diagnosis.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scripts.icunet_pair.protocol import require,CH
F0=500
FS=250
BOUND=8                 # assess the last 8 s, even on short technical controls
MIN_CORE=0.1            # half-width of region excluded from prediction check
THRESH=200.
LOCK=6                  # maximum half width in 250 Hz difference samples


def process(x,kind="iir"):
    """Comparable candidate filters. Output uV if input uV."""
    import mne
    if kind=="fir":
        filt=mne.filter.filter_data(x,F0,.5,45,method="fir",verbose="ERROR")
    else:
        o=4 if kind=="iir" else int(kind[3:])
        filt=mne.filter.filter_data(x,F0,.5,45,method="iir",
                iir_params=dict(order=o,ftype="butter",output="sos"),verbose="ERROR")
    return mne.filter.resample(filt,up=1,down=2,npad="auto",method="fft",pad="edge",verbose="ERROR")


@lru_cache(maxsize=5)
def library(kind="iir"):
    """Physical zero tail can be 1..500 samples. A 16 s input gives ample warmup."""
    # Kernel approximation relative to the full-length pipeline is checked separately.
    idx=np.arange(1,501)
    g=np.arange(-16*F0,0)[None,:]
    a=np.vstack([process((g < -i[:,None]).astype(float),kind)[:,-BOUND*FS:] for i in np.array_split(idx,10)])
    require(a.shape==(500,BOUND*FS) and np.isfinite(a).all(),"Invalid step library")
    return a


def locked_fit(data,*,kind="iir"):
    """One common time from 22 main electrodes. Estimation only on local differences.

    d[k] = x[k+1]-x[k]. Right-hand sample k+1 identifies the observed time.
    k is searched in the last 1 s plus a small margin. A file with no reset
    still gets a candidate. Its quality and amplitude must be checked.
    """
    x=data[:,-BOUND*FS:]
    require(x.shape==(len(CH),BOUND*FS) and np.isfinite(x).all(),"Invalid step input")
    start=BOUND*FS-FS-6
    d=np.diff(x[:,start:],axis=-1)
    e=np.linalg.norm(d,axis=0)
    k=int(e.argmax()+start+1)
    sl=slice(max(k-LOCK-1,0),min(k+LOCK,BOUND*FS))
    dx=np.diff(x[:,sl],axis=-1)
    guess=(BOUND*FS-k)*2
    lags=np.arange(max(1,guess-8),min(500,guess+8)+1,dtype=int)
    # Handle a rare dominant derivative just before the permitted search interval.
    if not len(lags):
        lags=np.array([500])
    win=library(kind)[lags-1]
    A=np.diff(win[:,sl],axis=-1)
    norms=(A*A).sum(1)
    dot=dx@A.T
    v=(dot**2).sum(0)/np.maximum(norms,1e-25)
    ix=int(np.argmax(v))
    coef=dot[:,ix]/max(norms[ix],1e-25)
    dc=win[ix]
    pred=np.outer(coef,dc)
    true_relative=-float(lags[ix])/F0
    t=np.arange(-BOUND*FS,0)/FS
    # Leave out the fitting region and step. Keep 4 s of earlier data.
    before=(t>=true_relative-4)&(t<true_relative-MIN_CORE)
    tail=t>=-4
    def energy(z):
        return float((z*z).sum())
    def explain(where):
        return 1-energy((x-pred)[:,where])/max(energy(x[:,where]),1e-30)
    p=x[:,before]
    y=pred[:,before]
    cross=float((p*y).sum()/np.sqrt(max(energy(p)*energy(y),1e-30)))
    fields=dict(lag_500=int(lags[ix]),jump_sample_right=k-BOUND*FS+data.shape[1],
                jump_diff_uv=float(e.max()),jump_diff_maxch_uv=float(abs(d[:,k-1-start]).max()),
                core_score=float(v[ix]/max(energy(dx),1e-30)),core_rms_uv=float(np.sqrt(np.mean(dx**2))),
                explained_before=explain(before),cosine_before=cross,explained_eof4=explain(tail),
                maxdc_uv=float(abs(coef).max()),median_absdc_uv=float(np.median(abs(coef))),
                n_positive_dc=int((coef>0).sum()),peak_resid_eof_uv=float(abs((x-pred)[:,tail]).max()),
                template_fitted_c=sum(int(abs(z)>200) for z in coef))
    return fields,coef,dc,pred


def fit_criteria(fields):
    """Strong descriptive morphology, independent of fixed-window peak selection."""
    return bool(fields["explained_before"]>=.9 and fields["core_score"]>=.95
                and fields["maxdc_uv"]>=200)


def fit_all_channels(y,fields,dc):
    """For auxiliary checks only. The time selected by the 22 electrodes stays fixed."""
    k=fields["jump_sample_right"]-y.shape[1]+BOUND*FS
    sl=slice(max(k-LOCK-1,0),min(k+LOCK,BOUND*FS))
    v=np.diff(dc[sl])
    scale=(np.diff(y[:,-BOUND*FS:][:,sl],axis=-1)@v)/max(v@v,1e-25)
    return scale[:,None]*dc


def remove(x, fields, dc=None):
    """Counterfactual morphologic subtraction. Never write back into x."""
    if dc is None:
        dc=library()[fields["lag_500"]-1]
    out=x.copy()
    if fit_criteria(fields):
        out[:,-BOUND*FS:]-=fit_all_channels(x,fields,dc)
    return out
