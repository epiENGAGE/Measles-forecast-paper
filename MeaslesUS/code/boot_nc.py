import sys; from model import *
tag='ks_latest'; B=int(sys.argv[1]) if len(sys.argv)>1 else 100
M=Panel(tag); R=pd.read_pickle(HERE+tag+'/results.pkl'); out=[]
rng=np.random.default_rng(5); lw=np.arange(M.W)
for scope,mask in (('pooled',np.ones(len(M.tt),bool)),('focal',M.reg)):
    h,th0=R['best']['V3']; S,C,N=M.build(*h); base=np.where(M.lab&mask)[0]
    byw={w:base[M.tt[base]==w] for w in lw}
    th,f3=fit(M,base,S,C,VAR['V3'],x0=th0); th2,f2=fit(M,base,S,C,VAR['V2'],x0=th0)
    print(scope,'full-data: delta_nc per 10pp =',round(th[4],3),'NLL V3',round(f3,1),'V2',round(f2,1),flush=True)
    out.append(dict(scope=scope,draw=-1,dnc=th[4],alpha=th[3],nll_gain=f2-f3))
    for b in range(B):
        pick=rng.choice(lw,len(lw)); rows=np.concatenate([byw[w] for w in pick])
        t_,f_=fit(M,rows,S,C,VAR['V3'],x0=th); out.append(dict(scope=scope,draw=b,dnc=t_[4],alpha=t_[3],nll_gain=np.nan))
    d=[o['dnc'] for o in out if o['scope']==scope and o['draw']>=0]; print(scope,'bootstrap dnc 95%:',np.percentile(d,[2.5,50,97.5]).round(3),flush=True)
pd.DataFrame(out).to_csv(HERE+tag+'/nc_bootstrap.csv',index=False)
