import sys; from model import *
R=pd.read_pickle(HERE+'ks_latest/results.pkl'); M=Panel.__new__(Panel)
for k in ['tt','ii','y','lab','reg','P','d1','rnd']: setattr(M,k,R[k])
c=pd.read_pickle(HERE+'ks_latest/c.pkl'); st=c.state.values[M.ii]
sp={'Population rank':R['bench']['B1 population rank'],'Nearest recent case':R['bench']['B2 nearest recent case (distance)'],'Care-seeking model (spatial holdout)':R['res']['oor_static']['raw']['V2']}
rows=[]
for s in ['TX','NM','KS','TX+NM+KS']:
    sm=M.lab&(M.reg if s=='TX+NM+KS' else (st==s))
    for nm,sc in sp.items():
        m=sm&np.isfinite(sc); ws=weekstats(M,sc,m); ev=ws[:,2].sum(); h10,h25=boot_cap(ws)
        rows.append(dict(state=s,model=nm,events=int(ev),AUC=round(roc_auc_score(M.y[m],sc[m]),2),top10=round(100*ws[:,3].sum()/ev),top10_lo=round(100*np.nanpercentile(h10,2.5)),top10_hi=round(100*np.nanpercentile(h10,97.5)),top25=round(100*ws[:,4].sum()/ev),top25_lo=round(100*np.nanpercentile(h25,2.5)),top25_hi=round(100*np.nanpercentile(h25,97.5))))
T=pd.DataFrame(rows); T.to_csv('perstate_table.csv',index=False); print(T.to_string(index=False))
