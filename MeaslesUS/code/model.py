import pandas as pd
import numpy as np
import warnings
import time
import sys
import os
from pathlib import Path

warnings.filterwarnings('ignore')

from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

HERE = str(Path(__file__).resolve().parents[1]) + os.sep

FOCAL = ['TX', 'NM', 'KS']
TS = 8
HOLD = 45
STEP = 4

print("Project folder:", HERE)

VAR={'V0':dict(k1=0,k2=0,sus=0),'V1':dict(k1=1,k2=0,sus=0),'V2':dict(k1=1,k2=1,sus=0),'V3':dict(k1=1,k2=1,sus=2),'V3b':dict(k1=1,k2=1,sus=1)}
LABEL={'V0':'Population only','V1':'+ recent-case gravity','V2':'+ care-seeking flow','V3':'+ non-citizen share','V3b':'+ non-citizen & Anabaptist'}
class Panel:
    def __init__(s,tag):
        d=HERE+tag+'/'; s.c=pd.read_pickle(d+'c.pkl'); s.cw=np.load(d+'cw.npy'); s.D=np.load(d+'D.npy').astype(float); s.ends=pd.read_pickle(d+'ends.pkl')
        s.n,s.W=s.cw.shape; c=s.c; s.pop=c.E_TOTPOP.values.astype(float)/1e5
        s.cum=np.concatenate([np.zeros((s.n,1)),np.cumsum(s.cw,1)],1); s.ever=s.cum>0
        s.fw=np.array([np.nonzero(s.cw[i])[0][0] if s.cw[i].sum()>0 else -1 for i in range(s.n)])
        s.tt,s.ii=np.where(~s.ever.T); s.y=(s.fw[s.ii]==s.tt).astype(float); s.lab=s.tt<s.W
        s.reg=c.state.isin(FOCAL).values[s.ii]; s.P=s.pop[s.ii]; s.xnc=(c.nc.values/10.)[s.ii]; s.xpl=(c.plain.values/100.)[s.ii]
        s._feats()
    def _feats(s):
        n,W,D=s.n,s.W,s.D
        def decayed(tau,L=8):
            R=np.zeros((n,W+1))
            for t in range(W+1):
                for k in range(1,L+1):
                    if t-k>=0: R[:,t]+=s.cw[:,t-k]*np.exp(-(k-1)/tau)
            return R
        s.Rs={tau:decayed(tau) for tau in (1.5,3.0)}; s.Sg={}; s.Cs={}; s.nat={}
        for g in (1.5,2.2,3.0):
            K=(D+10.0)**(-g)*1e3; np.fill_diagonal(K,0.0)
            for tau,R in s.Rs.items(): s.Sg[(g,tau)]=(K@R).astype(np.float32)
        for a in (0.5,1.0):
            pa=s.pop**a
            for rho in (50.,100.,200.):
                A=pa[:,None]*np.exp(-D/rho); np.fill_diagonal(A,0.0); den=A.sum(0)+pa; Pm=A/den[None,:]
                for tau,R in s.Rs.items(): s.Cs[(a,rho,tau)]=(Pm@R).astype(np.float32)
        for tau,R in s.Rs.items(): s.nat[tau]=np.log1p(R.sum(0))
        # benchmark features: distance to nearest county with a case in the last 3 weeks
        d1=np.full(len(s.tt),3000.)
        for t in range(1,W+1):
            k=np.where(s.tt==t)[0]; rec=np.where(s.cum[:,t]-s.cum[:,max(0,t-3)]>0)[0]
            if len(rec): Dr=D[np.ix_(s.ii[k],rec)].copy(); Dr[Dr==0]=np.inf; d1[k]=Dr.min(1)
        s.d1=d1; s.rnd=np.random.default_rng(1).random(len(s.tt))
    def build(s,g,tau,a,rho):
        S=s.Sg[(g,tau)][s.ii,s.tt].astype(float); C=s.Cs[(a,rho,tau)][s.ii,s.tt].astype(float) if a is not None else np.zeros(len(s.tt)); return S,C,s.nat[tau][s.tt]
def lam(th,S,C,P,xnc,xpl):
    lm,lk1,lk2,al,dn,dp=th; return np.exp(dn*xnc+dp*xpl)*P**al*(np.exp(lm)+np.exp(lk1)*S)+np.exp(lk2)*C
def nll(th,M,rows,S,C):
    l=lam(th,S[rows],C[rows],M.P[rows],M.xnc[rows],M.xpl[rows]); p=np.clip(1-np.exp(-l),1e-12,1-1e-9); yy=M.y[rows]
    return -(yy*np.log(p)+(1-yy)*np.log1p(-p)).sum()+0.5*(th[4]**2+th[5]**2)+0.05*(th[3]-1)**2
def fit(M,rows,S,C,v,x0=None):
    b=[(-16,0),(-16,4),(-16,4),(0,2),(-1,1),(-1,1)]
    if not v['k1']: b[1]=(-16,-16)
    if not v['k2']: b[2]=(-16,-16)
    if v['sus']==0: b[4]=(0,0); b[5]=(0,0)
    if v['sus']==2: b[5]=(0,0)
    x0=np.array([-9,-5,-5,.6,0,0.]) if x0 is None else x0; x0=np.clip(x0,[a for a,_ in b],[bb for _,bb in b])
    r=minimize(nll,x0,args=(M,rows,S,C),method='L-BFGS-B',bounds=b); return r.x,r.fun
def tune(M,log=print,mask=None):
    trn=np.where(M.lab&(M.tt<HOLD))[0] if mask is None else np.where(M.lab&mask)[0]; best={}
    for vn in ('V0','V1','V2'):
        v=VAR[vn]; res=[]
        if vn=='V0': combos=[(1.5,1.5,None,None)]
        elif vn=='V1': combos=[(g,t,None,None) for g in (1.5,2.2,3.0) for t in (1.5,3.0)]
        else: combos=[(g,t,a,r) for g in (1.5,2.2,3.0) for t in (1.5,3.0) for a in (0.5,1.0) for r in (50.,100.,200.)]
        for h in combos:
            S,C,N=M.build(*h); th,f=fit(M,trn,S,C,v); res.append((f,h,th))
        f,h,th=min(res,key=lambda z:z[0]); best[vn]=(h,th); log(f'tuned {vn}: hyper(gamma,tau,a,rho)={h} trainNLL={f:.1f}')
    best['V3']=(best['V2'][0],best['V2'][1]); best['V3b']=(best['V2'][0],best['V2'][1]); return best
def rolling(M,best,scope):
    """scope: 'pooled' (train all states, predict all), 'focal' (train+predict focal only), 'oor' (train non-focal, predict focal). Rolling origin, refit every STEP weeks on weeks<t0."""
    out={}
    for vn,v in VAR.items():
        h,th0=best[vn]; S,C,N=M.build(*h); p=np.full(len(M.tt),np.nan); th=th0
        for t0 in range(TS,M.W,STEP):
            trm={'pooled':np.ones(len(M.tt),bool),'focal':M.reg,'oor':~M.reg}[scope]; prm={'pooled':np.ones(len(M.tt),bool),'focal':M.reg,'oor':M.reg}[scope]
            rows=np.where(M.lab&(M.tt<t0)&trm)[0]; te=np.where((M.tt>=t0)&(M.tt<min(t0+STEP,M.W))&prm)[0]
            th,_=fit(M,rows,S,C,v,x0=th); p[te]=1-np.exp(-lam(th,S[te],C[te],M.P[te],M.xnc[te],M.xpl[te]))
        out[vn]=p
    return out
def calibrate(M,p):
    """rolling multiplicative hazard recalibration, separately for focal / non-focal rows, using only earlier (already-scored) weeks."""
    q=np.full_like(p,np.nan)
    for grp in (True,False):
        gm=(M.reg==grp)&np.isfinite(p)
        if gm.sum()==0: continue
        lam_=-np.log1p(-np.clip(p,0,1-1e-12))
        for t0 in range(TS,M.W,STEP):
            blk=gm&(M.tt>=t0)&(M.tt<t0+STEP); past=gm&(M.tt<t0)&M.lab
            s=1.0
            if (t0-TS)>=12 and past.sum()>0 and p[past].sum()>0: s=M.y[past].sum()/p[past].sum()
            q[blk]=1-np.exp(-s*lam_[blk])
    return q
rng_cache={}
def weekstats(M,score,mask,fr=(0.10,0.25)):
    """per-week hits in top fraction / events / at risk, random tie-breaking"""
    m=mask&np.isfinite(score); rows=[]
    for w in np.unique(M.tt[m]):
        k=np.where(m&(M.tt==w))[0]; sc=score[k]; yy=M.y[k]; o=np.lexsort((M.rnd[k],-sc)); r=[w,len(k),yy.sum()]
        for f in fr: r.append(yy[o[:max(1,int(np.ceil(f*len(k))))]].sum())
        rows.append(r)
    return np.array(rows)   # cols: week, at-risk, events, hits10, hits25
def boot_cap(ws,B=2000,seed=0):
    rng=np.random.default_rng(seed); n=len(ws); idx=rng.integers(0,n,(B,n)); ev=ws[idx,2].sum(1); h10=ws[idx,3].sum(1)/ev; h25=ws[idx,4].sum(1)/ev; return h10,h25
def benchmarks(M):
    pop=M.P.copy(); near=-M.d1; within=np.where(M.d1<150,M.P,0.0)+1e-9*M.P*0
    return {'B1 population rank':pop,'B2 nearest recent case (distance)':near,'B3 population among counties within 150 km of a recent case':within}
