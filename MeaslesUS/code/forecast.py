import sys; from model import *
tag='ks_latest'; M=Panel(tag); R=pd.read_pickle(HERE+tag+'/results.pkl'); W=M.W; c=M.c
out=None
for vn in ('V2','V3'):
    h,th=R['full_fit'][(vn,'pooled')]; S,C,N=M.build(*h); te=np.where(M.tt==W)[0]
    p=1-np.exp(-lam(th,S[te],C[te],M.P[te],M.xnc[te],M.xpl[te]))
    fin=pd.read_pickle(HERE+tag+'/platt_final.pkl')[vn]; lg=np.log(np.clip(p,1e-9,1-1e-9)/(1-np.clip(p,1e-9,1-1e-9))); p=1/(1+np.exp(-(fin[0]+fin[1]*lg)))
    d=pd.DataFrame({'fips':c.fips.values[M.ii[te]],'county':c.NAME.values[M.ii[te]],'state':c.state.values[M.ii[te]],'population':np.round(M.pop[M.ii[te]]*1e5),'noncitizen_pct':c.nc.values[M.ii[te]].round(1),'nearest_recent_case_km':M.d1[te].round(0),'prob_'+vn:p})
    out=d if out is None else out.merge(d[['fips','prob_'+vn]],on='fips')
out=out.sort_values('prob_V3',ascending=False); out['rank_V3']=np.arange(1,len(out)+1); out.insert(0,'as_of','2026-10-02 (prediction for week ending 2026-10-09)')
out.round(5).to_csv(HERE+'next_week_forecast.csv',index=False)
print('at risk',len(out),'expected new counties',round(out.prob_V3.sum(),1),' recent-case (3wk) counties',int((M.cum[:,W]-M.cum[:,W-3]>0).sum()))
print(out.head(20)[['rank_V3','county','state','population','nearest_recent_case_km','prob_V2','prob_V3']].to_string(index=False))
print(out[out.state.isin(FOCAL)].head(8)[['county','state','prob_V3']].to_string(index=False)); print(out.groupby('state').prob_V3.sum().sort_values(ascending=False).head(8).round(2).to_dict())
