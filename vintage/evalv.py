import sys; sys.path.insert(0,'/home/claude/final')
from model import *
R=pd.read_pickle('vintage_results.pkl'); V=Panel.__new__(Panel)
for k,v in R['V'].items(): setattr(V,k,v)
V.W=92; F=pd.read_pickle('/home/claude/final/jhu_raw/results.pkl'); M=Panel.__new__(Panel)
for k in ['tt','ii','y','lab','reg','P','d1','rnd']: setattr(M,k,F[k])
M.W=92
def row(label,Mo,sc,mask):
    ws=weekstats(Mo,sc,mask); ev=ws[:,2].sum(); h10,h25=boot_cap(ws); a=mask&np.isfinite(sc)
    return dict(model=label,events=int(ev),AUC=round(roc_auc_score(Mo.y[a],sc[a]),3),top10=round(100*ws[:,3].sum()/ev),top10_ci=f'{100*np.percentile(h10,2.5):.0f}-{100*np.percentile(h10,97.5):.0f}',top25=round(100*ws[:,4].sum()/ev),top25_ci=f'{100*np.percentile(h25,2.5):.0f}-{100*np.percentile(h25,97.5):.0f}')
for per,lo,hi in (('holdout weeks 45-91',45,92),('weeks 34-44',34,45)):
    mv=V.lab&(V.tt>=lo)&(V.tt<hi); mf=M.lab&(M.tt>=lo)&(M.tt<hi); out=[]
    for vn,nm in (('V1','Gravity'),('V2','Gravity + care-seeking'),('V3','+ non-citizen')):
        out.append(row('REAL-TIME snapshots: '+nm,V,R['preds'][vn],mv))
    out.append(row('REAL-TIME snapshots: nearest recent case',V,R['bench']['B2 nearest recent case (distance)'],mv)); out.append(row('REAL-TIME snapshots: population rank',V,R['bench']['B1 population rank'],mv))
    out.append(row('FINAL data (earlier backtest): Gravity + care-seeking',M,F['res']['pooled']['raw']['V2'],mf)); out.append(row('FINAL data (earlier backtest): nearest recent case',M,F['bench']['B2 nearest recent case (distance)'],mf))
    T=pd.DataFrame(out); print('\n==',per); print(T.to_string(index=False)); T.to_csv(f'vintage_{per[:5].strip().replace(" ","_")}.csv',index=False)
# revisions
rv=pd.read_csv('revision_stats.csv'); rv['gap']=rv.final_cases-rv.snap_cases; print('\nCases (weeks before origin) in final file but missing from the snapshot: median',rv.gap.median(),'max',rv.gap.max(),'; as pct of final: median',round(100*(rv.gap/rv.final_cases).median(),1))
print('counties with a case in final data but not yet in snapshot: median',(rv.final_counties-rv.snap_counties).median(),'max',(rv.final_counties-rv.snap_counties).max())
S=pd.read_pickle('snaps.pkl')['snaps']; Mp=Panel.__new__(Panel); fw=np.array([np.nonzero(np.load('/home/claude/final/jhu_raw/cw.npy')[i])[0][0] if np.load('/home/claude/final/jhu_raw/cw.npy')[i].sum()>0 else -1 for i in range(2153)]) if False else None
cw=np.load('/home/claude/final/jhu_raw/cw.npy'); fw=np.array([np.nonzero(cw[i])[0][0] if cw[i].sum()>0 else -1 for i in range(len(cw))])
dl=[]
for i in np.where(fw>=21)[0]:
    first=next((t for t in sorted(S) if S[t][i,:t].sum()>0),None)
    if first: dl.append(first-1-fw[i])
dl=np.array(dl); print('first-case reporting delay vs final dating (weeks): n',len(dl),'share same week',round(100*(dl<=0).mean()),'% ; <=1 wk',round(100*(dl<=1).mean()),'% ; median',np.median(dl),'; max',dl.max())
