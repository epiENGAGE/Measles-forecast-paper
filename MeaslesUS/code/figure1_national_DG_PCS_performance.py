"""Publication figure: nationwide forward-holdout first-case capture, DG-PCS vs simple benchmarks.

Run from the MeaslesUS project root in Spyder:
    %run code/figure1_national_DG_PCS_performance.py ks_latest

Required, already in project:
    ks_latest/mobility_2x2_pharmacy_table.csv
    paired_differences.csv (or tables/paired_differences.csv)

Preferred for exact benchmark confidence intervals:
    ks_latest/capture_table.csv

This script uses the paired difference table to reconstruct benchmark capture
point estimates from the exact DG-PCS rates. With capture_table.csv it also
uses exact week-bootstrap CI endpoints. If capture_table.csv is missing, it
uses the rounded benchmark CI endpoints published in the original V2 notes;
that choice is reported explicitly in the terminal and must be disclosed.

It does not fit models, does not use real patient flows, and does not add the
Texas/NM/Kansas geographic holdout to this national primary figure.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TAG = sys.argv[1] if len(sys.argv)>1 and not sys.argv[1].startswith('-') else 'ks_latest'
TFILE = ROOT / TAG / 'mobility_2x2_pharmacy_table.csv'
PFILE = ROOT / 'paired_differences.csv'
if not PFILE.exists():
    PFILE = ROOT / 'tables' / 'paired_differences.csv'
if not TFILE.is_file() or not PFILE.is_file():
    raise FileNotFoundError(f'Expected {TFILE} and {PFILE}; no model refit required.')
T = pd.read_csv(TFILE)
P = pd.read_csv(PFILE)
v = T.loc[(T.setting == 'Nationwide forward holdout wk45+') & (T.model=='DG+PCS')]
if len(v)!=1:
    raise ValueError('Expected exactly one national forward holdout DG-PCS result.')
v=v.iloc[0]
if int(v['events']) != 190:
    raise ValueError(f'Unexpected number of forward events: {v["events"]}')
comparison = 'pooled holdout wk45+, all states'
P = P[P.comparison == comparison]
benchmark_names = {
    'Population rank':'B1 population rank',
    'Nearest recent case':'B2 nearest recent case',
    'Distance gravity alone':'V1 gravity only',
}
point,lo,hi={}, {}, {}
for metric in ('top10','top25'):
    point[metric]={'DG-PCS':float(v[metric])}
    lo[metric]={'DG-PCS':float(v[metric+'_lo'])}
    hi[metric]={'DG-PCS':float(v[metric+'_hi'])}
    for name,partial in benchmark_names.items():
        q=P[(P.a=='V2 care-seeking') & P.b.str.contains(partial,regex=False) & (P.metric==metric)]
        if len(q)!=1: raise ValueError(f'Expected one V2-vs-{name} paired {metric} contrast, found {len(q)}')
        point[metric][name]=float(v[metric])-float(q.iloc[0].diff_pts)
# Percent confidence intervals as rounded in original boss evaluation notes; use exact source if available.
rounded_CI={
    'top10':{'Population rank':(22.,43.),'Nearest recent case':(40.,57.),'Distance gravity alone':(42.,58.)},
    'top25':{'Population rank':(46.,63.),'Nearest recent case':(58.,75.),'Distance gravity alone':(60.,75.)},
}
CI_source='benchmark endpoints rounded to the nearest percentage point in the original V2 notes'
for m in ('top10','top25'):
    for name in benchmark_names:
        lo[m][name], hi[m][name]=rounded_CI[m][name]
F=ROOT/TAG/'capture_table.csv'
if F.exists():
    C=pd.read_csv(F)
    aliases={
        'Population rank':['B1 population rank'],
        'Nearest recent case':['B2 nearest recent case (distance)'],
        'Distance gravity alone':['+ recent-case gravity'],
    }
    matched=True
    for m in ('top10','top25'):
        for name, candidates in aliases.items():
            s=C[(C.scope.isin(['pooled','bench'])) & (C['eval']=='all 33 states') & (C.period=='holdout wk45+') & C.model.isin(candidates)]
            if len(s)!=1:
                matched=False; continue
            # Match these confidence intervals to corresponding point estimates and ensure source parity.
            if abs(float(s.iloc[0][m])-point[m][name]) > 0.15:
                raise ValueError(f'Legacy benchmark {name} does not match the paired national V2 contrast.')
            lo[m][name]=float(s.iloc[0][m+'_lo'])
            hi[m][name]=float(s.iloc[0][m+'_hi'])
    CI_source='exact benchmark week-bootstrap intervals from '+str(F) if matched else ('mixed exact and rounded benchmark intervals; inspect capture_table.csv model labels')
print(f'National holdout: {int(v["events"])} first cases; CI source: {CI_source}')
for n in ['Population rank','Nearest recent case','Distance gravity alone','DG-PCS']:
    print(f'{n:24s} top10 {point["top10"][n]:6.2f}%  top25 {point["top25"][n]:6.2f}%')

plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':10.0,'axes.labelsize':10,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,
})
order=['Population rank','Nearest recent case','Distance gravity alone','DG-PCS']
y=np.arange(len(order))[::-1]
fig,axes=plt.subplots(1,2,figsize=(12.4,4.55),sharey=True)
muted='#7D8794'; primary='#225B8C'; ruler='#AAB2BA'
for j, (ax,m,title,chance) in enumerate(zip(axes,('top10','top25'),('Top 10% of at-risk counties','Top 25% of at-risk counties'),(10,25))):
    ax.axvline(chance,color=ruler,lw=1.2,linestyle=(0,(4,3)),zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.grid(color='#E6E9EC',lw=.7,alpha=.9)
    for i,name in enumerate(order):
        p=point[m][name]; lower=lo[m][name]; upper=hi[m][name]
        color=primary if name=='DG-PCS' else muted
        ax.plot([lower,upper],[y[i],y[i]],color=color,lw=2.4 if name=='DG-PCS' else 1.7,zorder=3,solid_capstyle='round')
        ax.plot([lower,lower],[y[i]-.085,y[i]+.085],color=color,lw=1.2,zorder=3)
        ax.plot([upper,upper],[y[i]-.085,y[i]+.085],color=color,lw=1.2,zorder=3)
        ax.scatter(p,y[i],s=62 if name=='DG-PCS' else 40,color=color,edgecolor='white',linewidth=.7,zorder=4)
        ax.text(min(96,upper+2.5),y[i],f'{p:.1f}%',fontsize=9.1,ha='left',va='center',color='#263645',weight='bold' if name=='DG-PCS' else 'normal')
    ax.set_xlim(0,100)
    ax.set_ylim(-.6,3.6)
    ax.set_xticks([0,25,50,75,100],['0','25','50','75','100'])
    ax.set_yticks(y,order)
    ax.tick_params(axis='y',length=0,pad=9,labelleft=True)
    ax.tick_params(axis='x',length=0)
    ax.set_xlabel('First-case events captured (%)',labelpad=10)
    ax.set_title(title,fontsize=10.7,loc='left',pad=13,weight='normal')
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#AAB2BA')
    ax.text(chance+2,-.50,f'Chance: {chance}%',ha='left',va='center',color='#626F79',fontsize=8.5)
fig.subplots_adjust(left=.22,right=.985,top=.84,bottom=.18,wspace=.16)
OUT=ROOT/'figures_publication';OUT.mkdir(exist_ok=True)
stem='Figure1_DG_PCS_national_capture'
for ext in ('pdf','svg','png'):
    dest=OUT/(stem+'.'+ext)
    fig.savefig(dest,dpi=600 if ext=='png' else None,facecolor='white',bbox_inches='tight',pad_inches=.12)
    print('Saved:',dest)
plt.close(fig)
