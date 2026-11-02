import sys; from model import *
M=Panel('ks_latest'); R=pd.read_pickle(HERE+'ks_latest/results.pkl'); best=R['best']; rows=[]
for vn in ('V1','V2','V3'):
    v=VAR[vn]; h,th0=best[vn]; S,C,N=M.build(*h); th=None
    for t0 in range(8,M.W+1,4):
        rw=np.where(M.lab&(M.tt<t0))[0]; th,_=fit(M,rw,S,C,v,x0=th)
        ev=int(M.y[rw].sum()); lm,lk1,lk2,al,dn,dp=th
        # decomposition on training rows: share of expected events from baseline/gravity vs care-seeking
        base=M.P[rw]**al*np.exp(dn*M.xnc[rw])*np.exp(lm); grav=M.P[rw]**al*np.exp(dn*M.xnc[rw])*np.exp(lk1)*S[rw]; care=np.exp(lk2)*C[rw]
        tot=base.sum()+grav.sum()+care.sum()
        rows.append(dict(variant=vn,origin=t0,events=ev,lnmu=lm,mu_per_100k_week=np.exp(lm),lnkG=lk1,lnkC=lk2,alpha=al,dN=dn,share_base=base.sum()/tot,share_gravity=grav.sum()/tot,share_care=care.sum()/tot))
D=pd.DataFrame(rows); D.round(3).to_csv('param_drift.csv',index=False)
pd.set_option('display.width',220)
print(D[D.variant=='V2'][['origin','events','mu_per_100k_week','alpha','lnkC','share_base','share_care']].round(3).to_string(index=False))
print(D[D.variant=='V3'][['origin','events','dN','alpha','lnkC','share_care']].round(3).iloc[[0,3,6,9,12,15,18,20]].to_string(index=False))
print(D[D.variant=='V1'][['origin','events','alpha','lnkG','share_gravity']].round(3).iloc[[0,3,6,9,12,15,18,20]].to_string(index=False))
# frozen test: fit on weeks <45, no refit
out={}
for vn in ('V1','V2','V3'):
    v=VAR[vn]; h,th0=best[vn]; S,C,N=M.build(*h); rw=np.where(M.lab&(M.tt<45))[0]; th,_=fit(M,rw,S,C,v,x0=th0); te=np.where(M.lab&(M.tt>=45))[0]
    p=np.full(len(M.tt),np.nan); p[te]=1-np.exp(-lam(th,S[te],C[te],M.P[te],M.xnc[te],M.xpl[te])); out[vn]=(p,th)
mask=M.lab&(M.tt>=45)
for vn in ('V1','V2','V3'):
    for nm,p in (('frozen at wk45',out[vn][0]),('rolling refit',R['res']['pooled']['raw'][vn])):
        ws=weekstats(M,p,mask); ev=ws[:,2].sum(); h10,h25=boot_cap(ws); a=mask&np.isfinite(p)
        print(vn,nm,'AUC %.3f top10 %.0f (%.0f-%.0f) top25 %.0f (%.0f-%.0f) pred/actual %.2f'%(roc_auc_score(M.y[a],p[a]),100*ws[:,3].sum()/ev,100*np.percentile(h10,2.5),100*np.percentile(h10,97.5),100*ws[:,4].sum()/ev,100*np.percentile(h25,2.5),100*np.percentile(h25,97.5),p[a].sum()/M.y[a].sum()))
# paired: frozen vs rolling V2
ws_f=weekstats(M,out['V2'][0],mask); ws_r=weekstats(M,R['res']['pooled']['raw']['V2'],mask); n=len(ws_f); idx=np.random.default_rng(7).integers(0,n,(2000,n))
for j,l in ((3,'top10'),(4,'top25')):
    d=(ws_f[idx,j].sum(1)-ws_r[idx,j].sum(1))/ws_f[idx,2].sum(1); print('frozen minus rolling V2',l,'%.1f pts (%.1f to %.1f)'%(100*(ws_f[:,j].sum()-ws_r[:,j].sum())/ws_f[:,2].sum(),100*np.percentile(d,2.5),100*np.percentile(d,97.5)))
