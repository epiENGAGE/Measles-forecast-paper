import sys; from model import *
rows=[]
for tag in ['ks_latest']:
    R=pd.read_pickle(HERE+tag+'/results.pkl'); M=Panel.__new__(Panel)
    for k in ['tt','ii','y','lab','reg','P','d1','rnd']: setattr(M,k,R[k])
    M.W=92; bm=R['bench']; hold=M.lab&(M.tt>=HOLD); val=M.lab&(M.tt>=TS)&(M.tt<HOLD); rng=np.random.default_rng(3)
    cmp=[('pooled holdout wk45+, all states',hold,R['res']['pooled']['cal']),('pooled validation wk8-44, all states',val,R['res']['pooled']['cal']),('spatial holdout, TX/NM/KS',M.lab&M.reg,{v:R['res']['oor_static']['raw'][v] for v in VAR})]
    for nm,mask,mods in cmp:
        wsm={v:weekstats(M,mods[v],mask) for v in ('V0','V1','V2','V3')}; wsb={b:weekstats(M,bm[b],mask) for b in bm}
        n=len(wsm['V2']); idx=np.random.default_rng(7).integers(0,n,(2000,n))
        def capb(ws,j): ev=ws[idx,2].sum(1); return ws[idx,j].sum(1)/ev
        for a,b,wa,wb in [('V2 care-seeking','B2 nearest recent case',wsm['V2'],wsb['B2 nearest recent case (distance)']),('V2 care-seeking','V1 gravity only',wsm['V2'],wsm['V1']),('V3 +non-citizen','V2 care-seeking',wsm['V3'],wsm['V2']),('V2 care-seeking','B1 population rank',wsm['V2'],wsb['B1 population rank'])]:
            for j,lab_ in ((3,'top10'),(4,'top25')):
                d=capb(wa,j)-capb(wb,j); rows.append(dict(comparison=nm,a=a,b=b,metric=lab_,diff_pts=100*(wa[:,j].sum()/wa[:,2].sum()-wb[:,j].sum()/wb[:,2].sum()),lo=100*np.percentile(d,2.5),hi=100*np.percentile(d,97.5),P_a_better=(d>0).mean()))
        # AUC paired bootstrap by week (300)
        wk=np.unique(M.tt[mask]); rows_by={w:np.where(mask&(M.tt==w))[0] for w in wk}
        for a,b,sa,sb in [('V2 care-seeking','B2 nearest recent case',mods['V2'],bm['B2 nearest recent case (distance)']),('V2 care-seeking','V1 gravity only',mods['V2'],mods['V1']),('V3 +non-citizen','V2 care-seeking',mods['V3'],mods['V2'])]:
            ok=np.isfinite(sa)&np.isfinite(sb); d=[]
            for _ in range(300):
                ix=np.concatenate([rows_by[w] for w in rng.choice(wk,len(wk))]); ix=ix[ok[ix]]
                if M.y[ix].sum()>0: d.append(roc_auc_score(M.y[ix],sa[ix])-roc_auc_score(M.y[ix],sb[ix]))
            ia=np.where(mask&ok)[0]; pt=roc_auc_score(M.y[ia],sa[ia])-roc_auc_score(M.y[ia],sb[ia])
            rows.append(dict(comparison=nm,a=a,b=b,metric='AUC',diff_pts=pt,lo=np.percentile(d,2.5),hi=np.percentile(d,97.5),P_a_better=(np.array(d)>0).mean()))
T=pd.DataFrame(rows); T.round(3).to_csv(HERE+'paired_differences.csv',index=False); pd.set_option('display.width',200); print(T.round(3).to_string(index=False))
