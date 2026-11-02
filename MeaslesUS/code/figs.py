import sys; from model import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tag='ks_latest'; T=pd.read_csv(HERE+tag+'/capture_table.csv'); R=pd.read_pickle(HERE+tag+'/results.pkl')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
def pick(scope,ev,per):
    t=T[(T.scope==scope)&(T['eval']==ev)&(T.period==per)]; return t
panels=[('Forward in time: weeks 45–91, all 33 states\n(190 first cases; trained only on earlier weeks)',[('pooled','all 33 states','holdout wk45+'),('bench','all 33 states','holdout wk45+')]),
        ('Spatial holdout: TX/NM/KS, all weeks\n(77 first cases; trained on the other 30 states only)',[('oor_static','TX/NM/KS','all weeks'),('bench','TX/NM/KS','all weeks')])]
names=['B1 population rank','B2 nearest recent case (distance)','+ recent-case gravity','+ care-seeking flow','+ non-citizen share']
short=['Population\nrank','Nearest\nrecent case','Gravity','Gravity +\ncare-seeking','+ non-citizen\nshare']
cols=['#9ca3af','#9ca3af','#2563eb','#1d4ed8','#c2410c']
fig,ax=plt.subplots(2,2,figsize=(11.5,7.6))
for j,(ttl,srcs) in enumerate(panels):
    t=pd.concat([pick(*s) for s in srcs]).set_index('model')
    for i,(m,mk) in enumerate((('top10','Share of first cases in weekly top 10% of at-risk counties'),('top25','… in top 25%'))):
        a=ax[i,j]; v=[t.loc[n,m] for n in names]; lo=[t.loc[n,m+'_lo'] for n in names]; hi=[t.loc[n,m+'_hi'] for n in names]
        a.bar(range(5),v,color=cols,width=.65,yerr=[np.array(v)-np.array(lo),np.array(hi)-np.array(v)],capsize=3,ecolor='#374151')
        a.axhline(10 if m=='top10' else 25,color='#6b7280',ls=':',lw=1); a.set_xticks(range(5)); a.set_xticklabels(short,fontsize=8.5); a.set_ylim(0,100); a.set_ylabel('% of first cases captured')
        for k,x in enumerate(v): a.text(k,x+(hi[k]-x)+2,f'{x:.0f}%',ha='center',fontsize=8.5)
        if i==0: a.set_title(ttl,fontsize=10,loc='left')
        a.text(0.01,0.93,mk,transform=a.transAxes,fontsize=8.5,color='#374151')
fig.text(0.01,0.005,'Bars: share of first-reported county cases that fell in the model’s top-ranked fraction each week. Whiskers: 95% bootstrap interval resampling weeks. Dotted line: random ranking.',fontsize=8,color='#4b5563')
plt.tight_layout(rect=(0,0.02,1,1)); plt.savefig(HERE+'fig1_capture.png',dpi=170); plt.close()
# calibration (pooled holdout, V3 calibrated)
M=Panel.__new__(Panel)
for k in ['tt','ii','y','lab','reg']: setattr(M,k,R[k])
p=pd.read_pickle(HERE+tag+'/platt_preds.pkl')['V3']; m=np.isfinite(p)&M.lab&(M.tt>=HOLD)
edges=[0,0.0005,0.001,0.0025,0.005,0.01,0.025,0.05,1]; b=np.digitize(p[m],edges)-1; rows=[]
for k in range(len(edges)-1):
    s=b==k
    if s.sum(): rows.append(dict(bin=f'{edges[k]:.4f}-{edges[k+1]:.4f}',n=int(s.sum()),pred=p[m][s].sum(),obs=M.y[m][s].sum()))
cal=pd.DataFrame(rows); cal.round(2).to_csv(HERE+'calibration_holdout.csv',index=False); print(cal.round(2).to_string(index=False))
fig,a=plt.subplots(figsize=(5.2,4.6)); a.loglog(cal.pred.clip(lower=.05)/cal.n,(cal.obs/cal.n).clip(lower=1e-5),'o',color='#c2410c'); lim=[1e-4,0.2]; a.plot(lim,lim,'--',color='#6b7280',lw=1)
a.set_xlabel('Mean predicted weekly probability'); a.set_ylabel('Observed share with a first case'); a.set_title('Calibration after rolling recalibration, weeks 45–91',fontsize=10,loc='left'); plt.tight_layout(); plt.savefig(HERE+'fig2_calibration.png',dpi=170); plt.close()
# forecast
f=pd.read_csv(HERE+'next_week_forecast.csv').head(15).iloc[::-1]
fig,a=plt.subplots(figsize=(7,5)); a.barh([f"{r.county.replace(' County','')}, {r.state}" for r in f.itertuples()],f.prob_V3*100,color='#c2410c',alpha=.9); a.set_xlabel('Probability of first reported case, week ending Oct 9 2026 (%)'); a.set_title('Highest-risk unaffected counties (recalibrated)',fontsize=10,loc='left'); plt.tight_layout(); plt.savefig(HERE+'fig3_forecast.png',dpi=170)
