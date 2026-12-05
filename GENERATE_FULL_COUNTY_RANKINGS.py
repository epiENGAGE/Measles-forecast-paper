#!/usr/bin/env python3
"""Full weekly risk rankings and cumulative capture for manuscript weeks 45–91.
Uses original seven-model prediction cache, or saved unified baseline forecasts.
Run from project root with script in code/. No model refitting.
"""
import argparse
import pickle
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EXPECTED = {'Population-distance (DG+PCS)': (99,148), 'Population only': (59,102), 'Distance to recent cases': (93,128), 'Distance-gravity': (97,131)}
BASE = next(iter(EXPECTED))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--predictions',type=Path,help='Original seven-model predictions.pkl')
    ap.add_argument('--run-dir',type=Path,help='Unified 16-model directory for baseline-only fallback')
    ap.add_argument('--reps',type=int,default=20000)
    args=ap.parse_args()
    root=args.root.resolve(); sys.path.insert(0,str(root/'code'))
    import acs_dgpcs_forward_holdout as core
    c,cw,D,ends=core.load_panel(root,'ks_latest'); F=core.construct_rows(c,cw,D)
    tt=F['tt']; ii=F['ii']; y=F['y'].astype(int)
    ids=np.flatnonzero((tt>=45)&(tt<=91)); tie=np.random.default_rng(1).random(len(tt))
    assert len(ids)==89936 and y[ids].sum()==190 and len(c)==2153
    cache=args.predictions or root/'figure2_seven_models_20261117_091550_544317'/'predictions.pkl'
    if cache.is_file():
        with cache.open('rb') as f: saved=pickle.load(f)
        for key,actual in [('county_index',ii),('week',tt),('event',y)]:
            if not np.array_equal(saved[key],actual): raise ValueError('Prediction cache does not match panel: '+key)
        scores={name: (np.asarray(saved['raw'][name]) if name in ('Population only','Distance to recent cases') else core.historical_recalibrate(F,np.asarray(saved['raw'][name]))) for name in EXPECTED}
    else:
        folder=args.run_dir or root/'unified_16_models_20261117_193202'
        f=folder/'holdout_predictions'/'model_01.csv.gz'
        df=pd.read_csv(f,dtype={'fips':str},float_precision='round_trip'); df.fips=df.fips.str.zfill(5)
        keys=pd.DataFrame({'week':tt[ids],'fips':c.fips.iloc[ii[ids]].to_numpy(),'event':y[ids]})
        joined=keys.merge(df,on=['week','fips'],how='left',validate='one_to_one',sort=False)
        if len(df)!=len(ids) or not np.array_equal(joined.event,joined.first_report): raise ValueError('Saved baseline does not match manuscript risk set')
        p=np.full(len(tt),np.nan); p[ids]=joined.cal.to_numpy(); scores={BASE:p}
        print('Original benchmark cache not found; generating primary-model rankings only. Supply --predictions for all four curves.')
    dest=root/'full_county_rankings_45_91'; dest.mkdir(exist_ok=True)
    thresholds=np.arange(101); records=[]; summaries=[]
    rng=np.random.default_rng(20261117); samples=rng.integers(0,47,size=(args.reps,47)); counts=np.zeros((args.reps,47),dtype=int); np.add.at(counts,(np.arange(args.reps)[:,None],samples),1)
    events=np.array([y[tt==w].sum() for w in range(45,92)]); den=counts@events; good=den>0
    fig,ax=plt.subplots(figsize=(7,5)); styles=['-','--','-.',':']
    for j,(name,p) in enumerate(scores.items()):
        if not np.isfinite(p[ids]).all(): raise ValueError('Missing scores: '+name)
        hits=[]
        for w in range(45,92):
            ix=np.flatnonzero(tt==w); ix=ix[np.lexsort((tie[ix],-p[ix]))]; n=len(ix); ranks=np.arange(1,n+1)
            # Exact original top-k rule: ceil(percent*n/100), with zero selecting none.
            k=(thresholds*n+99)//100; hits.append(np.r_[0,np.cumsum(y[ix])][k])
            records.append(pd.DataFrame({'model':name,'week':w,'week_ending':ends[w] if not hasattr(ends,'iloc') else ends.iloc[w],'fips':c.fips.iloc[ii[ix]].to_numpy(),'state':c.state.iloc[ii[ix]].to_numpy(),'rank':ranks,'eligible_counties':n,'rank_percent':100*ranks/n,'score':p[ix],'first_report':y[ix]}))
        h=np.array(hits); total=h.sum(axis=0); actual=(int(total[10]),int(total[25])); print(name,actual)
        if actual!=EXPECTED[name]: raise ValueError(f'Manuscript capture audit failed for {name}: {actual} != {EXPECTED[name]}')
        curve=100*total/events.sum(); draws=100*(counts[good]@h)/den[good,None]; lo,hi=np.quantile(draws,[.025,.975],axis=0)
        line,=ax.plot(thresholds,curve,styles[j],lw=2,label={'Population-distance (DG+PCS)':'Population-distance','Distance-gravity':'Distance-weighted exposure','Distance to recent cases':'Proximity to recent cases'}.get(name,name))
        if name==BASE: ax.fill_between(thresholds,lo,hi,color=line.get_color(),alpha=.16,label='Primary model: pointwise 95% CI'); ax.scatter([10,25],curve[[10,25]],color=line.get_color(),zorder=5)
        summaries.append(pd.DataFrame({'model':name,'top_percent':thresholds,'first_reports_captured':total,'total_first_reports':events.sum(),'capture_percent':curve,'ci_low_percent':lo,'ci_high_percent':hi}))
    ax.plot([0,100],[0,100],color='0.5',lw=1,ls='--',label='Random ranking (approx.)'); ax.set(xlim=(0,100),ylim=(0,100),xlabel='Highest-risk eligible counties (%)',ylabel='First reports captured (%)'); ax.legend(loc='lower right',fontsize=8,frameon=False); fig.tight_layout()
    rankings=pd.concat(records,ignore_index=True); rankings.to_csv(dest/'full_weekly_county_rankings.csv.gz',index=False); rankings[rankings.first_report==1].to_csv(dest/'observed_first_report_ranks.csv',index=False); pd.concat(summaries,ignore_index=True).to_csv(dest/'cumulative_capture.csv',index=False)
    fig.savefig(dest/'cumulative_capture.pdf'); fig.savefig(dest/'cumulative_capture.png',dpi=300); plt.close(fig)
    print('Saved:',dest); print('Confidence intervals are pointwise, conditional on fitted forecasts; week resampling does not fully account for temporal dependence.')

if __name__=='__main__': main()
