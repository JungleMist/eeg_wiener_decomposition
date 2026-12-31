"""Independent integer decoders for the two regular layouts in this dataset.

The narrow contract is intentional. Refuse discontinuities, annotations beyond
a simple EDF+C record clock, unexpected channel changes, or mixed rates. Never
open a file in write mode. No names, dates or free text from recording headers
are emitted. All exported times are seconds from sample zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
from scripts.icunet_pair.protocol import CH, AUX, group_check, map_channels, order_check, require

EEG=tuple("Fp1 Fp2 F7 F3 Fz F4 F8 FC3 FCz FC4 T7 C3 Cz C4 T8 CP3 CPz CP4 P7 P3 Pz P4 P8 O1 Oz O2".split())
EXTRA=AUX+("Erbs","Mass")


@dataclass
class Record:
    sha: str
    names: tuple
    fs: int
    secs: int
    step: np.ndarray
    location: np.ndarray
    digital: np.ndarray
    signals: np.ndarray
    status: np.ndarray | None
    analogue_error: float
    fp_filter: str

    @property
    def picks(self):
        return map_channels(self.names,CH)

    @property
    def x(self):
        return self.signals[self.picks]

    @property
    def bdf(self):
        return self.status is not None


def i24(raw):
    """Signed two's-complement little-endian triples."""
    b=np.frombuffer(raw,dtype=np.uint8).reshape(-1,3).astype(np.int32)
    return b[:,0]+(b[:,1]<<8)+((b[:,2] ^ 128)-128)*65536


def read(path, *, state="ec", expect=None, component=False, compare=True):
    """Use header calibration, then compare all actual physical channels with MNE."""
    p=Path(path)
    buf=p.read_bytes()
    digest=hashlib.sha256(buf).hexdigest()
    require(expect is None or digest==expect, f"Input changed {p.name}")
    b=p.suffix.lower()==".bdf"
    require(b or p.suffix.lower()==".edf", "Unknown data type")
    require(state in {"ec","eo"} and (not b or state=="ec"),"Unrecognized acquisition")
    head,sec,ns=int(buf[184:192]),int(buf[236:244]),int(buf[252:256])
    fs=500 if b else 250
    require(head==(1+ns)*256 and sec>0 and float(buf[244:252])==1., "Wrong record duration or header")
    require(buf[:8].strip()==(b"\xffBIOSEMI" if b else b"0") and
            buf[192:236].strip()==(b"24BIT" if b else b"EDF+C"),"Unexpected format")
    def entries(start,width):
        offset=256+ns*start
        return tuple(buf[offset+i*width:offset+(i+1)*width].decode("latin-1").strip() for i in range(ns))
    src=entries(0,16);names=src[:-1]
    expected=EEG+(EXTRA if state=="ec" else ())
    order_check(names,expected)
    require(src[-1]==("Status" if b else "EDF Annotations"),"Unexpected final channel")
    map_channels(names,CH)
    require(set(entries(96,8)[:-1])=={"uV"},"Unexpected physical units")
    pf=set(entries(136,80)[:-1])
    require(len(pf)==1,"Inconsistent prefilter metadata")
    fp_filter=next(iter(pf))
    if not component:
        require(fp_filter==("HP:0.0Hz LP:100Hz" if b else "HP:0.5Hz LP:45.0Hz"),
                f"Changed prefilter metadata {fp_filter}")
    mins,maxs,low,high=[np.array(entries(i,8)[:-1],float) for i in (104,112,120,128)]
    require(np.all(np.isfinite([mins,maxs,low,high])) and np.all(maxs>mins) and
            np.all(high==(8388607 if b else 32767)) and np.all(low==(-8388608 if b else -32767)),
            "Nonstandard calibration")
    sizes=list(map(int,entries(216,8)))
    # 91 s control needs only six bytes for the longest '+90' clock.
    clock_samples=(len(str(sec-1))+5)//2
    require(sizes==[fs]*(ns-1)+[fs if b else clock_samples],"Mixed sample rates or extra TALs")
    require(len(buf)==head+sum(sizes)*sec*(3 if b else 2), "File size mismatch")
    if b:
        data=i24(memoryview(buf)[head:]).reshape(sec,sum(sizes))
        status=data[:,-fs:].ravel()
    else:
        data=np.frombuffer(buf,offset=head,dtype="<i2").reshape(sec,sum(sizes))
        status=None
        for j,row in enumerate(data[:,-clock_samples:]):
            require(row.tobytes()==(f"+{j}\x14\x14".encode()).ljust(2*clock_samples,b"\0"),
                    f"Nonmonotone clock, gap or annotation in second {j}")
    d=data[:,:(ns-1)*fs].reshape(sec,ns-1,fs).transpose(1,0,2).reshape(ns-1,-1)
    require(np.all(d.min(1)>=low) and np.all(d.max(1)<=high),"Outside digital range")
    step=(maxs-mins)/(high-low)
    location=mins-low*step
    x=d*step[:,None]+location[:,None]
    require(np.isfinite(x).all(),"Nonfinite signal")
    max_error=None
    if compare:
        import mne
        with (mne.io.read_raw_bdf if b else mne.io.read_raw_edf)(p,preload=False,verbose="ERROR") as r:
            order_check(r.ch_names,src if b else names)
            require(r.n_times==sec*fs and r.info["sfreq"]==fs and len(r.annotations)==0,"Reader mismatch")
            y=r.get_data(picks=list(names))*1e6
        max_error=float(abs(x-y).max())
        require(max_error<1e-6, f"MNE disagreement {max_error} uV")
    return Record(digest,names,fs,sec,step,location,d,x,status,max_error,fp_filter)


def waveform(x,fs,names,seconds=None,allow_flat=False):
    """Per physical channel, per complete 4 s window. Check remainder separately."""
    order_check(names,CH)
    seconds=x.shape[1]//fs if seconds is None else seconds
    require(x.ndim==2 and len(x)==len(names) and x.shape[-1]>=seconds*fs and seconds>=4
            and np.isfinite(x).all(),"Invalid signal dimensions")
    w=seconds//4
    data=x[:,:w*4*fs].reshape(len(names),w,4*fs)
    mask=np.ptp(data,-1)>0
    zero=(~mask)&(data[:,:,0]==0)
    require(allow_flat or mask.all(),f"Unexpected flat signal {np.argwhere(~mask)[:1]}")
    return {"valid":int(mask.sum()),"total":int(mask.size),"flat_zero":int(zero.sum()),
            "flat_constant":int((~mask&~zero).sum()),"whole_flat":int((np.ptp(x,axis=1)==0).sum()),
            "min_nonflat":int(mask.sum(axis=0).min()),
            "by_window":" ".join(map(str,mask.sum(0))),"by_channel":" ".join(map(str,mask.sum(1))),
            "extra_samples":seconds*fs-w*4*fs,
            "extra_nonflat":int((np.ptp(x[:,w*4*fs:seconds*fs],axis=1)>0).sum()) if seconds>4*w else None}


def source_check(r):
    idx=r.picks
    order_check([r.names[i] for i in idx],CH)
    info=group_check()
    return dict(sha=r.sha,rate=r.fs,seconds=r.secs,names=" ".join(r.names),indices=" ".join(map(str,idx)),
                present=len(idx),missing=0,padded=0,planned=info["planned"],resolved=info["resolved"],
                targets=info["targets"],mne_max_error_uv=r.analogue_error,header=r.fp_filter,
                **waveform(r.x,r.fs,CH,allow_flat=r.bdf))
