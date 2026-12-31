"""Paired, subject-equal inference conditional on the fitted models."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .protocol import require

B=5000


def ci(v):
    return tuple(np.quantile(v,[.025,.975]))


def est(k,v,bootstrap):
    return {k:float(v),**dict(zip([k+"_lo",k+"_hi"],ci(bootstrap)))}


def safe_corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan
    return float(stats.spearmanr(x,y).statistic)


def paired_p(v):
    v=np.asarray(v)
    require(np.isfinite(v).all(),"Missing primary comparison")
    if not np.any(v):
        return 1.
    return float(stats.wilcoxon(v,zero_method="wilcox",alternative="two-sided",
                                method="asymptotic").pvalue)


def holm(p):
    p=np.asarray(p)
    order=np.argsort(p)
    z=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return z[np.argsort(order)]


def reduce_mean(z,codes,n):
    """Unweighted visits within person, rows ordered as supplied with common codes."""
    z=np.asarray(z,np.float64)
    require(len(z)==len(codes),"Aggregation mismatch")
    y=np.zeros((n,)+z.shape[1:])
    np.add.at(y,codes,z)
    counts=np.bincount(codes,minlength=n)
    require(np.min(counts)>0 and len(counts)==n,"Missing participant")
    return y/counts.reshape((-1,)+(1,)*(z.ndim-1))


def pair_score(d):
    return (d>0).astype(float)+(d==0)*.5


def loss(y,p):
    p=np.clip(p,1e-12,1-1e-12)
    return -np.where(y,np.log(p),np.log1p(-p))


def auc_matrix(pos,neg):
    return pair_score(pos[:,None]-neg[None,:])


def rank_weighted(a,v):
    """Mid-distribution ranks under multinomial resampling, retaining ties."""
    _,ix=np.unique(v,return_inverse=True)
    w=np.empty_like(a)
    order=np.argsort(ix)
    left=np.r_[0,1+np.flatnonzero(np.diff(ix[order]))]
    grp=np.add.reduceat(a[:,order],left,axis=1)
    w[:]=(grp.cumsum(axis=1)-.5*grp)[:,ix]
    return w


class Bootstrap:
    def __init__(self,labels,n_boot=B,seed=731):
        self.y=np.asarray(labels,dtype=np.int8)
        self.n=len(self.y)
        self.m=self.y.astype(bool)
        self.w=np.zeros((n_boot,self.n))
        rng=np.random.default_rng(seed)
        for key in np.unique(self.y):
            loc=np.where(self.y==key)[0]
            self.w[:,loc]=rng.multinomial(len(loc),np.repeat(1/len(loc),len(loc)),size=n_boot)
        self.w/=self.n
        require(np.allclose(self.w.sum(1),1),"Bad bootstrap weights")

    def mean(self,k,v):
        v=np.asarray(v,float)
        require(v.shape==(self.n,) and np.isfinite(v).all(),"Bad outcome "+k)
        return est(k,v.mean(),self.w@v)

    def rho(self,k,x,y):
        r=safe_corr(x,y)
        if not np.isfinite(r):
            return {k:np.nan,k+"_lo":np.nan,k+"_hi":np.nan}
        values=[]
        for j in range(0,len(self.w),250):
            w=self.w[j:j+250]
            a,b=rank_weighted(w,x)-.5,rank_weighted(w,y)-.5
            sd=np.sqrt((w*a*a).sum(1)*(w*b*b).sum(1))
            values.extend((w*a*b).sum(1)[sd>1e-12]/sd[sd>1e-12])
        return est(k,r,values)

    def auc(self,p):
        if p.ndim==2:
            require(p.shape==(self.n,2),"Expected paired states")
            prob=auc_matrix(p[:,0],p[:,1])
            boots=((self.w@prob)*self.w).sum(1)
        else:
            a=self.m
            prob=auc_matrix(p[a],p[~a])
            boots=((self.w[:,a]@prob)*self.w[:,~a]).sum(1)/(a.mean()*(~a).mean())
        return prob.mean(),boots

    def metrics(self,p):
        require(np.isfinite(p).all() and p.shape[0]==self.n,"Invalid predictions")
        auc,samples=self.auc(p)
        out=est("auc",auc,samples)
        if p.ndim==2:
            a=loss(np.array([[1,0]]),p).mean(1)
            b=.5*((p[:,0]>=.5).astype(float)+(p[:,1]<.5))
            out.update(self.mean("paired",pair_score(p[:,0]-p[:,1])))
        else:
            a=loss(self.y,p)
            b=(self.m==(p>=.5))*.5/np.where(self.m,self.m.mean(),(~self.m).mean())
        out.update(self.mean("loss",a),**self.mean("bacc",b))
        return out,a,samples
