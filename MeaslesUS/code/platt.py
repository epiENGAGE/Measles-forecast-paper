import sys; from model import *
from sklearn.linear_model import LogisticRegression
tag='ks_latest'; R=pd.read_pickle(HERE+tag+'/results.pkl'); M=Panel.__new__(Panel)
for k in ['tt','ii','y','lab','reg']: setattr(M,k,R[k])
M.W=92
def platt(p,tt0_min=TS):
    q=np.full_like(p,np.nan); lg=lambda x: np.log(np.clip(x,1e-9,1-1e-9)/(1-np.clip(x,1e-9,1-1e-9)))
    for t0 in range(TS,M.W,STEP):
        blk=np.isfinite(p)&(M.tt>=t0)&(M.tt<t0+STEP); past=np.isfinite(p)&(M.tt<t0)&M.lab
        if t0-TS>=12 and M.y[past].sum()>=20:
            lr=LogisticRegression(C=1e6,max_iter=500).fit(lg(p[past]).reshape(-1,1),M.y[past]); q[blk]=lr.predict_proba(lg(p[blk]).reshape(-1,1))[:,1]
        else: q[blk]=p[blk]
    return q
pc={}
for vn in ('V2','V3'): pc[vn]=platt(R['res']['pooled']['raw'][vn])
pd.to_pickle(pc,HERE+tag+'/platt_preds.pkl')
for vn in ('V3',):
    q=pc[vn]; m=np.isfinite(q)&M.lab&(M.tt>=HOLD)
    edges=[0,0.0005,0.001,0.0025,0.005,0.01,0.025,0.05,1]; b=np.digitize(q[m],edges)-1; rows=[]
    for k in range(len(edges)-1):
        s=b==k
        if s.sum(): rows.append(dict(bin=f'{edges[k]:.4f}-{edges[k+1]:.4f}',n=int(s.sum()),pred=q[m][s].sum(),obs=M.y[m][s].sum())); 
    print(pd.DataFrame(rows).round(1).to_string(index=False)); print('total pred',q[m].sum().round(1),'obs',M.y[m].sum())
    ll=lambda p_:-(M.y[m]*np.log(np.clip(p_[m],1e-9,1))+(1-M.y[m])*np.log(np.clip(1-p_[m],1e-9,1))).mean()
    base=M.y[m].mean(); l0=-(base*np.log(base)+(1-base)*np.log(1-base)); raw=R['res']['pooled']['raw'][vn]; cal=R['res']['pooled']['cal'][vn]
    print('log-loss skill vs constant: raw',round(1-ll(raw)/l0,3),'scale-cal',round(1-ll(cal)/l0,3),'platt',round(1-ll(q)/l0,3))
# final platt for forecast (all out-of-sample pooled predictions weeks 8-91)
lg=lambda x: np.log(np.clip(x,1e-9,1-1e-9)/(1-np.clip(x,1e-9,1-1e-9))); fin={}
for vn in ('V2','V3'):
    p=R['res']['pooled']['raw'][vn]; m=np.isfinite(p)&M.lab; lr=LogisticRegression(C=1e6,max_iter=500).fit(lg(p[m]).reshape(-1,1),M.y[m]); fin[vn]=(lr.intercept_[0],lr.coef_[0,0]); print(vn,'final platt intercept/slope',np.round(fin[vn],3))
pd.to_pickle(fin,HERE+tag+'/platt_final.pkl')
