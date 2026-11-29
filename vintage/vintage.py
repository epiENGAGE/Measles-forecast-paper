import sys; sys.path.insert(0,'/home/claude/final')
from model import *
S_=pd.read_pickle('snaps.pkl'); snaps=S_['snaps']; M0=Panel('jhu_raw'); c=M0.c; n,W=M0.n,M0.W; D=M0.D; final=M0.cw
G_,TAU,A_,RHO=1.5,3.0,0.5,100.0
K=(D+10.0)**(-G_)*1e3; np.fill_diagonal(K,0.0); pa=M0.pop**A_; A=pa[:,None]*np.exp(-D/RHO); np.fill_diagonal(A,0.0); Pm=A/(A.sum(0)+pa)[None,:]
origins=sorted(snaps); ts_=[t for t in origins if t<=W]   # 22..92
def cumk(cw,t): return cw[:,:t].sum(1)
rows=dict(tt=[],ii=[],y=[],S=[],C=[],N=[],d1=[]); revis=[]
for t in ts_:
    cw=snaps[t]; known=cumk(cw,t)>0; ar=np.where(~known)[0]
    R=np.zeros(n)
    for k in range(1,9):
        if t-k>=0: R+=cw[:,t-k]*np.exp(-(k-1)/TAU)
    Sg=K@R; Cg=Pm@R; N=np.log1p(R.sum()); rec=np.where(cw[:,max(0,t-3):t].sum(1)>0)[0]
    if len(rec): Dr=D[np.ix_(ar,rec)].copy(); Dr[Dr==0]=np.inf; d1=Dr.min(1)
    else: d1=np.full(len(ar),3000.)
    if t<W: nxt=cumk(snaps[t+1],t+1)>0 if (t+1) in snaps else None
    else: nxt=None
    y=(nxt[ar]).astype(float) if nxt is not None else np.zeros(len(ar))
    rows['tt']+= [t]*len(ar); rows['ii']+=list(ar); rows['y']+=list(y); rows['S']+=list(Sg[ar]); rows['C']+=list(Cg[ar]); rows['N']+=[N]*len(ar); rows['d1']+=list(d1)
    # revision stats: cases (weeks<t) in final data vs in snapshot
    fin=final[:,:t]; revis.append(dict(t=t,snap_cases=cw[:,:t].sum(),final_cases=fin.sum(),snap_counties=(cw[:,:t].sum(1)>0).sum(),final_counties=(fin.sum(1)>0).sum()))
V=Panel.__new__(Panel); V.c=c; V.n=n; V.W=W
V.tt=np.array(rows['tt']); V.ii=np.array(rows['ii']); V.y=np.array(rows['y']); V.lab=V.tt<W; V.reg=c.state.isin(FOCAL).values[V.ii]
V.P=M0.pop[V.ii]; V.xnc=(c.nc.values/10.)[V.ii]; V.xpl=(c.plain.values/100.)[V.ii]; V.rnd=np.random.default_rng(1).random(len(V.tt)); V.d1=np.array(rows['d1'])
Sx=np.array(rows['S']); Cx=np.array(rows['C']); Nx=np.array(rows['N'])
print('vintage rows',len(V.tt),'labelled events',int(V.y[V.lab].sum()),'origins',V.tt.min(),'-',V.tt.max(),flush=True)
pd.DataFrame(revis).to_csv('revision_stats.csv',index=False)
# rolling-origin fit on vintage features, same hyperparameters (tuned on final data, weeks<45)
VARS={k:VAR[k] for k in ('V0','V1','V2','V3')}; preds={}; T0=34
for vn,v in VARS.items():
    p=np.full(len(V.tt),np.nan); th=None
    for t0 in range(T0,W,STEP):
        rws=np.where(V.lab&(V.tt<t0))[0]; te=np.where((V.tt>=t0)&(V.tt<min(t0+STEP,W)))[0]
        th,_=fit(V,rws,Sx,Cx,v,x0=th); p[te]=1-np.exp(-lam(th,Sx[te],Cx[te],V.P[te],V.xnc[te],V.xpl[te]))
    preds[vn]=p; print(vn,'done',flush=True)
bench={'B1 population rank':V.P.copy(),'B2 nearest recent case (distance)':-V.d1}
pd.to_pickle(dict(V=dict(tt=V.tt,ii=V.ii,y=V.y,lab=V.lab,reg=V.reg,rnd=V.rnd,P=V.P),preds=preds,bench=bench),'vintage_results.pkl')
