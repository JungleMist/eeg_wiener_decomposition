"""Common unit of inference for retrospective scores. Each person is one cluster."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr,mannwhitneyu
from scripts.icunet_pair.protocol import require
from scripts.icunet_pair.statistics import Bootstrap,reduce_mean,est,auc_matrix


class Cohort:
    def __init__(self,df,state,split):
        require(split in ("dev","test","all") and state in ("ec","eo"),"Unknown study arm")
        selected=(df.state==state)
        if split!="all":
            selected&=(df.fold==0) if split=="test" else (df.fold>0)
        u=df[selected]
        self.state=state
        self.split=split
        self.index=u.index.to_numpy()
        self.ids,self.code=np.unique(u.pid,return_inverse=True)
        self.n=len(self.ids)
        self.counts=np.bincount(self.code)
        self.y=self.avg(u.diagnosis.to_numpy()).astype(np.int8)
        self.f=self.avg(u.fold.to_numpy()).astype(int)
        self.boot=Bootstrap(self.y)
        self.meta=dict(state=state,split=split,n=self.n,visits=len(u),mdd=int(self.y.sum()),
                       control=int(self.n-self.y.sum()))
        require(np.array_equal(u.diagnosis,self.y[self.code]) and np.array_equal(u.fold,self.f[self.code])
                and u.id.is_unique and u.pid.nunique()==self.n,"Visit identity error")
        if "jump_s" in u:
            self.time=self.avg(u.jump_s)
            self.early=self.avg((u.jump_s<120.1).astype(int))
            self.peak=self.avg(np.log(u.cut_max_uv))
            require(np.isin(self.early,[0,1]).all(),"A participant has visits on both sides")
            self.early=self.early.astype(bool)

    def avg(self,x):
        return reduce_mean(np.asarray(x),self.code,self.n)

    def empirical(self,p):
        met,loss,bs=self.boot.metrics(p)
        require(p.shape==self.y.shape and np.all((0<=p)&(p<=1)) and
                abs(roc_auc_score(self.y,p)-met["auc"])<1.e-10,"Invalid AUROC")
        return met,loss,bs

    def overlap(self,p):
        m=self.y==1
        ctrl=~m
        require(self.early[m].all(),"MDD outside the reference region")
        early=ctrl&self.early
        late=ctrl&~self.early
        def within(mask):
            a=auc_matrix(p[m],p[mask])
            w=self.boot.w
            v=w[:,mask].sum(1)
            keep=v>0
            b=((w[:,m]@a)*w[:,mask]).sum(1)[keep]/m.mean()/v[keep]
            return a.mean(),b
        e,eb=within(early)
        l,lb=within(late)
        require(abs((e*early.sum()+l*late.sum())/ctrl.sum()-roc_auc_score(self.y,p))<1e-10,"Pair mismatch")
        return dict(**est("shared_auc",e,eb),**est("other_auc",l,lb),shared_valid=len(eb),
              n_early_control=early.sum(),n_late_control=late.sum(),n_early_mdd=m.sum(),
              p_early_control=p[early].mean(),p_late_control=p[late].mean(),p_mdd=p[m].mean(),
              fp05_early=int((p[early]>=.5).sum()),fp05_late=int((p[late]>=.5).sum()),
              rho_ctrl_time=spearmanr(p[ctrl],self.time[ctrl]).statistic,
              rho_ctrl_peak=spearmanr(p[ctrl],self.peak[ctrl]).statistic,
              rho_mdd_peak=spearmanr(p[m],self.peak[m]).statistic)

    def gap(self,v):
        y=self.y.astype(bool)
        w=self.boot.w
        bs=(w[:,~y]@v[~y])/(~y).mean()-(w[:,y]@v[y])/y.mean()
        return float(v[~y].mean()-v[y].mean()),bs

    def share(self,v):
        require(np.isfinite(v).all() and v.min()>=0 and v.max()<=1,"Invalid power fraction")
        gap,bs=self.gap(v)
        u=v[self.y==0];z=v[self.y==1]
        sd=np.sqrt(((len(u)-1)*u.var(ddof=1)+(len(z)-1)*z.var(ddof=1))/(len(v)-2))
        return dict(**est("gap",gap,bs),control_mean=u.mean(),mdd_mean=z.mean(),
                    d=gap/sd if sd else np.nan,p=mannwhitneyu(u,z,alternative="two-sided").pvalue),bs


def diff(p1,p0):
    a,x,b,s=p1
    u,y,c,t=p0
    return dict(**est("delta_auc",a["auc"]-u["auc"],b-c),change_loss=a["loss"]-u["loss"],
                flip05=((s>=.5)!=(t>=.5)).mean(),mean_abs_dp=np.mean(abs(s-t)))
