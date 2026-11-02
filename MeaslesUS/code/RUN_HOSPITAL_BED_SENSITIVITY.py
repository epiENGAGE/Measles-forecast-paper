# -*- coding: utf-8 -*-
"""Exploratory HIFLD hospital-capacity benchmark for MeaslesUS (Spyder: Run -> Run).

This is NOT a reproduction of the historical 'hospital beds as care-seeking
DESTINATION weight' model. No implementation or input dataset for that model was
available in the uploaded code archive. This script instead compares a *static*
hospital-bed-count and beds-per-population rank against SAVED reference forecasts
for the SAME eligible county-weeks. It DOES NOT fit a transmission/spread model,
modify the dashboard, or claim hospital beds measure patient travel.

Outputs (aggregate only):
    hospital_bed_audit/RESULTS_README.txt
    hospital_bed_audit/matched_metrics.csv
    hospital_bed_audit/weekly_aggregate.csv
    hospital_bed_audit/bed_data_quality.csv
    hospital_bed_audit/paired_capture_differences.csv
    hospital_bed_audit/hifld_hospitals_raw.csv (if successfully downloaded)

Inputs:
    MeaslesUS/code/data/map_results.sqlite
    MeaslesUS/ks_latest/c.pkl, cw.npy, ends.pkl (or jhu_raw equivalent)
    HIFLD hospital CSV with COUNTYFIPS,BEDS (facility-level) OR HIFLD API.
    HIFLD county-level CSV with fips, beds also supported.

Analysis: no model refitting; weeks 45-91 by default. Forecasts are drawn from
an archived-snapshot series (one genuine snapshot, pre-target-week if available).
Its AUC will NOT be directly equal to the paper's retrospective DG-PCS AUC.

Required: numpy, pandas (already included with Anaconda/Spyder).
"""
from pathlib import Path
import csv
import gzip
import io
import json
import math
import sqlite3
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd

# ======== EDIT IF YOUR PROJECT IS ELSEWHERE ===========================
ROOT = Path.home() / 'Downloads' / 'MeaslesUS'
DB = ROOT / 'code' / 'data' / 'map_results.sqlite'
HOSPITAL_CSV = ''   # optional local CSV file containing COUNTYFIPS,BEDS
PANEL_PREFERENCE = ('ks_latest', 'jhu_raw', 'ks_mid', 'ks_earliest')
OUTPUT = ROOT / 'hospital_bed_audit'
START_EVAL_WEEK = 45  # same development/holdout cutoff as original analysis
END_EVAL_WEEK = 91
ONLY_PREWEEK_GENUINE_SNAPSHOTS = True
DATASET = 'reentry_2d'
SCHEDULE = 'four_week'
RULE = 'A_never'   # first-ever cases, matching panel first-event outcomes
ALLOCATION = 'population'
# =====================================================================

HOSPITAL_TYPE_MODE = 'acute_and_critical'  # also accepts 'all'

HIFLD_QUERY = ('https://services.arcgis.com/XG15cJAlne2vxtgt/'
               'ArcGIS/rest/services/Hospitals_hifld/FeatureServer/0/query')

def find_panel():
    for tag in PANEL_PREFERENCE:
        folder = ROOT / tag
        if all((folder / name).is_file() for name in ('c.pkl','cw.npy','ends.pkl')):
            return folder
    raise FileNotFoundError(
        'Missing original county-week panel. Expected ks_latest/c.pkl, cw.npy, '
        'ends.pkl (or jhu_raw) in: '+str(ROOT)+'\n'
        'This test uses saved outcomes; it does not create or invent them.')


def download_hifld():
    """Try official HIFLD ArcGIS service; fails openly if unavailable."""
    print('Fetching public HIFLD hospital capacity records...',flush=True)
    all_rows=[]
    for offset in range(0, 30000, 1000):
        params={'f':'json','where':'1=1','outFields':'*',
                'returnGeometry':'false','resultOffset':offset,
                'resultRecordCount':1000,'orderByFields':'OBJECTID ASC'}
        url=HIFLD_QUERY+'?'+urllib.parse.urlencode(params)
        req=urllib.request.Request(url, headers={'User-Agent':'MeaslesUS-capacity-audit/1.0'})
        with urllib.request.urlopen(req,timeout=30) as response:
            data=json.loads(response.read().decode('utf-8'))
        if 'error' in data:
            raise RuntimeError('HIFLD server error: '+str(data['error']))
        rows=[v['attributes'] for v in data.get('features',[]) if 'attributes' in v]
        all_rows.extend(rows)
        if len(rows)<1000:
            break
    if not all_rows:
        raise RuntimeError('HIFLD server returned zero facilities')
    cols=set().union(*[set(x) for x in all_rows[:20]])
    if not {'BEDS','COUNTYFIPS'}.issubset(cols):
        raise ValueError('HIFLD server did not provide BEDS and COUNTYFIPS fields: '+str(cols))
    p=OUTPUT/'hifld_hospitals_raw.csv'
    pd.DataFrame(all_rows).to_csv(p,index=False)
    print('Archived',len(all_rows),'hospital records to',p,flush=True)
    return p


def resolve_bed_file():
    if HOSPITAL_CSV:
        p=Path(HOSPITAL_CSV).expanduser()
        if not p.is_file(): raise FileNotFoundError(p)
        return p
    for folder in [ROOT,ROOT/'data',ROOT/'hospital_bed_audit',ROOT/'code'/'data']:
        for name in ['hospital_beds_county.csv','hospitals_hifld.csv',
                     'Hospitals.csv','hifld_hospitals_raw.csv']:
            p=folder/name
            if p.is_file():
                print('Using hospital file:',p,flush=True)
                return p
    try:
        return download_hifld()
    except Exception as err:
        print('Public data download unavailable:',err)
        print('Choose a downloaded HIFLD hospital CSV with COUNTYFIPS and BEDS.')
        from tkinter import Tk, filedialog
        root=Tk();root.withdraw();root.attributes('-topmost',True)
        choice=filedialog.askopenfilename(
            title='Select a HIFLD hospitals CSV (COUNTYFIPS,BEDS)',
            initialdir=str(ROOT),filetypes=[('CSV files','*.csv'),('All files','*.*')],
            parent=root)
        root.destroy()
        if not choice:
            raise FileNotFoundError('No hospital capacity file selected. '
                                    'Download a HIFLD Hospitals CSV and rerun.') from err
        return Path(choice)


def beds_from_csv(path):
    h=pd.read_csv(path,dtype=str,low_memory=False)
    h.columns=[x.strip().lower() for x in h.columns]
    fcol=next((x for x in ('countyfips','county_fips','fips','geoid') if x in h.columns),None)
    bcol=next((x for x in ('beds','bed_count','hospital_beds','total_beds') if x in h.columns),None)
    if not fcol or not bcol:
        raise ValueError('Hospital file needs COUNTYFIPS and BEDS columns; found '+str(list(h.columns)))
    h['fips']=h[fcol].str.strip().str.replace(r'\.0$','',regex=True).str.zfill(5)
    h=h[h.fips.str.fullmatch(r'\d{5}',na=False)].copy()
    h['bed']=pd.to_numeric(h[bcol],errors='coerce')
    # HIFLD uses -999 / negative numbers as missing, NEVER as 0 beds.
    h['bed_valid']=np.isfinite(h['bed'])&(h['bed']>=0)
    if 'country' in h.columns:
        h=h[h.country.fillna('USA').str.upper().isin(['USA','US','UNITED STATES'])]
    if 'type' in h.columns and HOSPITAL_TYPE_MODE == 'acute_and_critical':
        h=h[h['type'].fillna('').str.upper().str.contains(
            r'GENERAL ACUTE|CRITICAL ACCESS',regex=True)].copy()
        print('Restricted hospital types to general acute-care and critical-access.')
    if 'status' in h.columns:
        statuses=h.status.fillna('').str.upper().str.strip()
        # Only use an open-only filter when a meaningful open/closed status exists.
        closed=statuses.str.contains(r'CLOSED|INACTIVE',regex=True)
        h=h[~closed].copy()
    grp=h.groupby('fips',sort=False).agg(
        listed_facilities=('fips','size'),
        valid_bed_facilities=('bed_valid','sum'),
        total_known_beds=('bed',lambda s:float(s[s>=0].sum())),
    ).reset_index()
    grp['unknown_beds_facilities']=grp.listed_facilities-grp.valid_bed_facilities
    grp['complete_beds']=grp.unknown_beds_facilities==0
    return grp,h


def read_panel():
    folder=find_panel()
    print('Reading outcomes from:',folder,flush=True)
    c=pd.read_pickle(folder/'c.pkl')
    cw=np.load(folder/'cw.npy')
    ends=pd.to_datetime(pd.read_pickle(folder/'ends.pkl'))
    if cw.shape[0]!=len(c) or cw.shape[1]!=len(ends):
        raise ValueError('Panel dimensions do not match c.pkl and ends.pkl')
    county=pd.DataFrame({'fips':c['fips'].astype(str).str.zfill(5),
                         'pop':pd.to_numeric(c['E_TOTPOP'],errors='coerce')})
    assert county.fips.is_unique
    # First-ever event only; risk set excludes counties already reporting before week t.
    first=np.where((cw>0).any(axis=1),np.argmax(cw>0,axis=1),-1)
    risk=[]
    for t in range(len(ends)):
        if not START_EVAL_WEEK<=t<=END_EVAL_WEEK: continue
        elig=(first==-1)|(first>=t)
        # Retain only county-week outcome and eligibility, not individual cases.
        risk.append(pd.DataFrame({'fips':county.fips[elig].to_numpy(),
                                  'week':str(ends[t].date()),
                                  'event':(first[elig]==t).astype(int),
                                  'pop':county['pop'][elig].to_numpy()}))
    if not risk:
        raise ValueError('No eligible evaluation weeks in original panel')
    return pd.concat(risk,ignore_index=True),county,folder.name


def pick_forecasts(known_weeks):
    if not DB.is_file():raise FileNotFoundError('Missing database: '+str(DB))
    q='''SELECT forecast_week_end,snapshot_timestamp,commit_hash,payload
         FROM runs WHERE dataset=? AND refit_schedule=? AND reentry_rule=?
         AND allocation=? ORDER BY forecast_week_end,snapshot_timestamp'''
    chosen={}
    with sqlite3.connect(f'file:{DB.as_posix()}?mode=ro',uri=True) as con:
        for week,stamp,commit,payload in con.execute(q,(DATASET,SCHEDULE,RULE,ALLOCATION)):
            if week not in known_weeks:continue
            if str(commit).startswith('simulated_'):continue
            # Only use genuine forecasts made before the target week began.
            issued=pd.to_datetime(stamp,utc=True,errors='coerce')
            if pd.isna(issued): continue
            start=pd.Timestamp(week).tz_localize('UTC')-pd.Timedelta(days=6)
            if ONLY_PREWEEK_GENUINE_SNAPSHOTS and issued>=start: continue
            # Pick the EARLIEST qualifying genuine snapshot per target week.
            if week not in chosen or issued<chosen[week][0]:
                chosen[week]=(issued,gzip.decompress(payload))
    if not chosen:
        raise ValueError('No matched genuine pre-week forecasts found in SQLite. '
                         'Check the panel and SQLite forecast date ranges.')
    rec=[]
    for week,(_,payload) in sorted(chosen.items()):
        table=pd.read_csv(io.BytesIO(payload),dtype={'fips':str})
        table.fips=table.fips.str.zfill(5)
        if not {'fips','p','in_panel','eligibility'}.issubset(table.columns):
            raise ValueError('Unexpected forecast payload columns')
        table=table[['fips','p','in_panel','eligibility']]
        table=table.rename(columns={'p':'model_p'})
        table['week']=week
        rec.append(table)
    return pd.concat(rec,ignore_index=True),len(chosen)


def auc_rank(y,score):
    """Tie-correct nonparametric AUC without sklearn."""
    n1=int(np.sum(y));n0=len(y)-n1
    if n0==0 or n1==0:return float('nan')
    rank=pd.Series(score).rank(method='average').to_numpy()
    return (rank[np.asarray(y)==1].sum()-n1*(n1+1)/2)/(n1*n0)


def run_metrics(df,score_col):
    weeks=[];ys=[];scores=[]
    for wk,g in df.groupby('week',sort=True):
        g=g.sort_values(['fips'])
        y=g.event.to_numpy(dtype=int)
        s=g[score_col].to_numpy(dtype=float)
        # Deterministic tie-break by FIPS (no sampling new random ranks).
        idx=np.argsort(-s,kind='stable')
        n=len(g)
        h10=int(y[idx[:int(np.ceil(.1*n))]].sum())
        h25=int(y[idx[:int(np.ceil(.25*n))]].sum())
        weeks.append([wk,n,int(y.sum()),h10,h25])
        ys.extend(y.tolist());scores.extend(s.tolist())
    w=pd.DataFrame(weeks,columns=['week','eligible','events','captured_10','captured_25'])
    events=int(w.events.sum())
    if events==0:raise ValueError('Matched weeks contain no first-case events')
    return dict(weeks=len(w),county_weeks=len(df),events=events,
                AUC=auc_rank(np.array(ys),np.array(scores)),
                top10_pct=100*w.captured_10.sum()/events,
                top25_pct=100*w.captured_25.sum()/events),w


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    panel,county,panel_name=read_panel()
    bedfile=resolve_bed_file()
    beds,facility=beds_from_csv(bedfile)
    qc=pd.DataFrame([{
        'file':str(bedfile),'records_with_valid_fips':len(facility),
        'counties_with_listed_facilities':len(beds),
        'facilities_with_known_nonnegative_beds':int(facility.bed_valid.sum()),
        'facilities_with_missing_or_invalid_beds':int((~facility.bed_valid).sum()),
        'counties_with_any_unknown_bed_count':int((~beds.complete_beds).sum()),
        'analysis_panel_counties':len(county),
        'analysis_panel_counties_with_facility_record':int(county.fips.isin(beds.fips).sum()),
        'panel_source':panel_name
    }])
    qc.to_csv(OUTPUT/'bed_data_quality.csv',index=False)
    # Missing hospital in registry is treated as ZERO *listed* beds only.
    county=county.merge(beds[['fips','total_known_beds','complete_beds','listed_facilities']],on='fips',how='left')
    county['beds_listed']=county['total_known_beds'].fillna(0)
    county['beds_per_100k_listed']=county['beds_listed']/county['pop']*1e5
    county['beds_complete']=(county['complete_beds'].fillna(True)).astype(bool)
    panel=panel.drop(columns='pop').merge(county[['fips','beds_listed','beds_per_100k_listed','beds_complete']],on='fips',how='inner')
    pred,nweeks=pick_forecasts(set(panel.week.unique()))
    joined=panel.merge(pred,on=['fips','week'],how='inner',validate='one_to_one')
    joined['model_p']=pd.to_numeric(joined.model_p,errors='coerce')
    joined['in_panel']=pd.to_numeric(joined.in_panel,errors='coerce')
    joined=joined[(joined.in_panel==1)&np.isfinite(joined.model_p)&joined.beds_complete&
                  np.isfinite(joined.beds_per_100k_listed)].copy()
    # All ranks receive identical matched eligible county-weeks and outcomes.
    if joined.empty: raise ValueError('No matched eligible county-weeks after alignment')
    rows=[];weekly=[]
    for kind,col in [('Saved DG-PCS forecast','model_p'),
                     ('Listed hospital beds (count)','beds_listed'),
                     ('Listed beds per 100k','beds_per_100k_listed')]:
        result,series=run_metrics(joined,col)
        result['ranking']=kind
        rows.append(result)
        series['ranking']=kind
        weekly.append(series)
    metrics=pd.DataFrame(rows)[['ranking','weeks','county_weeks','events','AUC','top10_pct','top25_pct']]
    metrics.to_csv(OUTPUT/'matched_metrics.csv',index=False,float_format='%.5f')
    perweek=pd.concat(weekly,ignore_index=True)
    perweek.to_csv(OUTPUT/'weekly_aggregate.csv',index=False)
    # Paired week-resampling CI for capture percentage-point difference.
    base=perweek[perweek.ranking=='Saved DG-PCS forecast'].sort_values('week')
    pairs=[]
    rng=np.random.default_rng(527)
    for kind in ['Listed hospital beds (count)','Listed beds per 100k']:
        alternate=perweek[perweek.ranking==kind].sort_values('week')
        if list(base.week)!=list(alternate.week):
            raise ValueError('Internal error: mismatched comparison weeks')
        idx=rng.integers(0,len(base),(2000,len(base)))
        b=base.reset_index(drop=True)
        a=alternate.reset_index(drop=True)
        ev=b.events.to_numpy()[idx].sum(axis=1)
        for field,label in [('captured_10','top10'),('captured_25','top25')]:
            deltas=(a[field].to_numpy()[idx].sum(axis=1)
                    -b[field].to_numpy()[idx].sum(axis=1))*100/np.maximum(ev,1)
            point=(a[field].sum()-b[field].sum())*100/b.events.sum()
            pairs.append(dict(contrast=kind+' minus saved DG-PCS',metric=label,
                              difference_pp=point,
                              lower_95_pp=float(np.percentile(deltas[ev>0],2.5)),
                              upper_95_pp=float(np.percentile(deltas[ev>0],97.5))))
    paired=pd.DataFrame(pairs)
    paired.to_csv(OUTPUT/'paired_capture_differences.csv',index=False,float_format='%.4f')
    text=[
        'EXPLORATORY HOSPITAL-BED CAPACITY BENCHMARK (NOT DESTINATION MODEL)',
        '='*68,
        'Hospital source: '+str(bedfile),
        'Hospital provider: HIFLD if using HIFLD source; verify local CSV provenance.',
        'Hospital facility restriction: '+HOSPITAL_TYPE_MODE+' (when TYPE exists).',
        'Original panel: '+panel_name,
        f'Forecast scenario: {DATASET}/{SCHEDULE}/{RULE}/{ALLOCATION}',
        'Genuine snapshots only: YES',
        f'Pre-target-week only: {ONLY_PREWEEK_GENUINE_SNAPSHOTS}',
        'First-case outcomes: original saved county-week panel.',
        'Evaluation: original weeks 45-91 intersected with snapshot forecasts.',
        f'Forecast weeks selected: {nweeks}. Matched weeks: {joined.week.nunique()}',
        'No new measles model fitted. Bed count & bed density are simple static rankings.',
        'Not a reproduction of old hospital-bed destination-weight sensitivity.',
        'No observed origin-destination hospital visits; hospital beds are NOT patient travel.',
        'AUC is based on archived forecasts, not directly comparable to manuscript retrospective AUC.',
        'Rank threshold is calculated within each week on the SAME eligible counties for all 3 rankings.',
        'Unknown/negative HIFLD BEDS values are excluded (not treated as zero).',
        'Counties absent from the hospital registry have 0 LISTED beds, not verified zero capacity.',
        '',
        metrics.to_string(index=False, float_format=lambda x:f'{x:.3f}'),
        '',
        'PAIRED CAPTURE DIFFERENCE (hospital rank minus saved model; 95% week-bootstrap CI):',
        paired.to_string(index=False, float_format=lambda x:f'{x:.2f}'),
        '',
        'INTERPRETATION:',
        'This tests whether local hospital capacity alone is associated with subsequent first reports.',
        'It does NOT test whether capacity-weighted care-seeking destinations improve spatial forecasts.',
        'For a true 3-way hospital-vs-pharmacy-vs-PCS head-to-head, original study inputs and',
        'a matched destination-weighted model implementation are still necessary.',
    ]
    (OUTPUT/'RESULTS_README.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('\n'.join(text))
    print('\nFiles saved to:',OUTPUT,flush=True)

if __name__=='__main__':
    main()
