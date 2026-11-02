import sys; from model import *
tag=sys.argv[1]; R=pd.read_pickle(HERE+tag+'/results.pkl'); M=Panel.__new__(Panel)
for k in ['tt','ii','y','lab','reg','P','d1','rnd']: setattr(M,k,R[k])
M.W=92
def cap_table(scopekey,kind,mask,label,models):
    rows=[]
    for nm,sc in models.items():
        ws=weekstats(M,sc,mask); ev=ws[:,2].sum(); h10,h25=boot_cap(ws)
        a=mask&np.isfinite(sc); auc=roc_auc_score(M.y[a],sc[a]) if M.y[a].sum()>0 else np.nan
        rows.append(dict(setting=label,model=nm,events=int(ev),AUC=round(auc,3),top10=100*ws[:,3].sum()/ev,top10_lo=100*np.percentile(h10,2.5),top10_hi=100*np.percentile(h10,97.5),top25=100*ws[:,4].sum()/ev,top25_lo=100*np.percentile(h25,2.5),top25_hi=100*np.percentile(h25,97.5),
          pred_over_actual=(sc[a].sum()/M.y[a].sum()) if nm in LABEL.values() else np.nan))
    return pd.DataFrame(rows)
def benchmarks_(R,M): return R['bench']
hold=M.lab&(M.tt>=HOLD); val=M.lab&(M.tt>=TS)&(M.tt<HOLD)
out=[]
for sc,lab_ in (('pooled','Trained on all 33 states'),('focal','Trained on TX/NM/KS only'),('oor','Trained on the other 30 states')):
    if sc not in R['res']: continue
    for cal in ('raw','cal'):
        mods={LABEL[v]:R['res'][sc][cal][v] for v in VAR}
        if cal=='cal':
            for per,mk in (('holdout wk45+',hold),('validation wk8-44',val)):
                for reg_,rm in (('all 33 states',np.ones(len(M.tt),bool)),('TX/NM/KS',M.reg),('other 30',~M.reg)):
                    if sc!='pooled' and reg_!='TX/NM/KS': continue
                    t=cap_table(sc,cal,mk&rm,f'{lab_} | evaluated on {reg_} | {per}',mods); t['scope']=sc; t['period']=per; t['eval']=reg_; out.append(t)
bench=R['bench']
for per,mk in (('holdout wk45+',hold),('validation wk8-44',val)):
    for reg_,rm in (('all 33 states',np.ones(len(M.tt),bool)),('TX/NM/KS',M.reg),('other 30',~M.reg)):
        t=cap_table('b','b',mk&rm,f'Benchmarks | evaluated on {reg_} | {per}',bench); t['scope']='bench'; t['period']=per; t['eval']=reg_; out.append(t)
if 'oor_static' in R['res']:
    mods={LABEL[v]:R['res']['oor_static']['raw'][v] for v in VAR}
    t=cap_table('o','o',M.lab&M.reg,'Spatial holdout: trained on other 30 states (all weeks), tested on TX/NM/KS (all weeks)',mods); t['scope']='oor_static'; t['period']='all weeks'; t['eval']='TX/NM/KS'; out.append(t)
    bm=benchmarks_(R,M); t=cap_table('b','b',M.lab&M.reg,'Benchmarks on TX/NM/KS (all weeks)',bm); t['scope']='bench'; t['period']='all weeks'; t['eval']='TX/NM/KS'; out.append(t)
T=pd.concat(out); T.round(3).to_csv(HERE+tag+'/capture_table.csv',index=False)
pd.set_option('display.width',250)
sel=T[(T.scope=='oor_static')|(T.period=='all weeks')]
print(sel[['setting','model','events','AUC','top10','top10_lo','top10_hi','top25','top25_lo','top25_hi','pred_over_actual']].round(2).to_string(index=False))
