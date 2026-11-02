"""Nationwide latent-allocation sensitivity with ORIGINAL V2 rolling fitting and EVERY timestamp evaluation.

Run from Jupyter (all available history, all timestamps, process-parallel):
%run "C:/Users/nj7786/Downloads/MeaslesUS/code/run_latent_sa_rolling_ALL_TIMESTAMPS_PARALLEL.py" --draws 300 --overwrite --workers 4

Training coefficients: newly estimated original-panel DG-PCS V2 fits on weekly or 4-week origins; out-of-panel
cases NEVER contribute to estimation. Each prior changes the UNKNOWN location
of cases, not the fitted underlying hazard model. This is deliberately a
conditional, fixed-coefficient sensitivity analysis, NOT independently refitted
latent-variable likelihoods. See README for limitations.
"""
import argparse
import hashlib
import json
import os
import importlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

STATES = dict(x.split(':') for x in "Alabama:AL|Alaska:AK|Arizona:AZ|Arkansas:AR|California:CA|Colorado:CO|Connecticut:CT|Delaware:DE|District of Columbia:DC|Florida:FL|Georgia:GA|Hawaii:HI|Idaho:ID|Illinois:IL|Indiana:IN|Iowa:IA|Kansas:KS|Kentucky:KY|Louisiana:LA|Maine:ME|Maryland:MD|Massachusetts:MA|Michigan:MI|Minnesota:MN|Mississippi:MS|Missouri:MO|Montana:MT|Nebraska:NE|Nevada:NV|New Hampshire:NH|New Jersey:NJ|New Mexico:NM|New York:NY|North Carolina:NC|North Dakota:ND|Ohio:OH|Oklahoma:OK|Oregon:OR|Pennsylvania:PA|Rhode Island:RI|South Carolina:SC|South Dakota:SD|Tennessee:TN|Texas:TX|Utah:UT|Vermont:VT|Virginia:VA|Washington:WA|West Virginia:WV|Wisconsin:WI|Wyoming:WY".split('|'))
PAR_NAMES=['log_baseline','log_gravity','log_care_flow','population_exponent','noncitizen_effect','plain_effect']
PRIORS=['uniform','population','surveillance']

def fips(x):
    return x.astype('string').str.replace(r'\.0$','',regex=True).str.zfill(5)

def dates(x):
    return pd.to_datetime(x, format='mixed',utc=True,errors='coerce').dt.tz_convert(None).dt.normalize()

def load_snapshot(path,cutoff):
    a=pd.read_csv(path,dtype={'location_id':'string'})
    needed={'location_id','location_name','date','value'}
    if not needed.issubset(a.columns):raise ValueError(f'{path}: missing {needed-set(a.columns)}')
    a['date']=dates(a['date'])
    a['value']=pd.to_numeric(a.value,errors='coerce')
    a=a.loc[a.date.notna() & a.date.le(cutoff) & a.value.gt(0)].copy()
    if not np.allclose(a.value,a.value.round()):raise ValueError('Noninteger case totals')
    a['value']=a.value.astype(int)
    return a

def region_members(root,geo):
    p=root/'latent_region_membership.csv'
    if not p.exists():
        pd.DataFrame(columns=['location_name','fips']).to_csv(p,index=False)
    z=pd.read_csv(p,dtype={'fips':'string'})
    if z.empty:return {}
    if not {'location_name','fips'}.issubset(z):raise ValueError('Region mapping requires location_name,fips')
    z['fips']=fips(z.fips)
    if not set(z.fips).issubset(set(geo.fips)):raise ValueError('Region mapping contains unknown FIPS')
    return {k:set(v.fips) for k,v in z.groupby(z.location_name.str.strip().str.lower())}

def split(a,geo,membership):
    known=[]; ambiguous=[]; audit=[]
    fmap={x:i for i,x in enumerate(geo.fips)}
    st_idx={st:np.flatnonzero(geo.state.to_numpy()==st) for st in geo.state.unique()}
    pattern=r'(?i)\b(?:region|district|area|upstate|central|northern|southern|eastern|western|northwest|southwest|northeast|southeast)\b'
    for r in a.itertuples(index=False):
        name=str(r.location_name).strip(); key=name.lower(); code=fips(pd.Series([r.location_id])).iloc[0]
        if pd.isna(code):code=''
        if code=='40109':
            audit.append((name,str(r.date.date()),int(r.value),'SKIP_ANOMALOUS_40109',0));continue
        region=bool(pd.Series([name]).str.contains(pattern,regex=True).iloc[0])
        if code in fmap and not region:
            known.append((code,r.date,int(r.value)));continue
        st=STATES.get(name.rsplit(',',1)[-1].strip())
        if not st or st not in st_idx:
            audit.append((name,str(r.date.date()),int(r.value),'SKIP_UNKNOWN_STATE',0));continue
        if key in membership:
            opts=np.array([fmap[x] for x in membership[key] if geo.state.iloc[fmap[x]]==st],dtype=int)
            label='explicit_region_membership'
        elif region:
            opts=np.array([],dtype=int);label='SKIP_REGION_NEEDS_MEMBERSHIP'
        else:
            opts=st_idx[st];label='whole_state_unknown_county'
        audit.append((name,str(r.date.date()),int(r.value),label,len(opts)))
        if len(opts):ambiguous.append((name,r.date,int(r.value),opts,label))
    known=pd.DataFrame(known,columns=['fips','date','value'])
    audit=pd.DataFrame(audit,columns=['location_name','date','cases','status','candidate_count'])
    return known,ambiguous,audit

def friday(date):
    # Reporting week ending on the next Friday, inclusive.
    return pd.Timestamp(date)+pd.Timedelta(days=(4-pd.Timestamp(date).weekday())%7)

def recency_and_status(geo, known, ambiguous, rng, prior, last_end, lookup, pop):
    n=len(geo); total=np.zeros(n); rec=np.zeros(n)
    # Earlier observed county-attributed reports only; NO future surveillance.
    grouped=known.groupby('fips').value.sum() if len(known) else pd.Series(dtype=float)
    for r in known.itertuples(index=False):
        j=lookup.get(r.fips)
        if j is None:continue
        total[j]+=r.value
        lag=(last_end-friday(r.date)).days//7+1
        if 1<=lag<=8:rec[j]+=r.value*np.exp(-(lag-1)/3.)
    for name,date,count,options,source in ambiguous:
        if prior=='uniform':w=np.ones(len(options))
        elif prior=='population':w=pop[options].copy()
        else:
            # Time-specific known cases, before the ambiguous report date.
            earlier=known.loc[known.date<date].groupby('fips').value.sum() if len(known) else pd.Series(dtype=float)
            z=np.array([earlier.get(geo.fips.iloc[j],0.) for j in options])
            w=np.sqrt(pop[options])*(1+z)
        w=np.maximum(w,1e-12);w=w/w.sum()
        v=rng.multinomial(count,w)
        total[options]+=v
        lag=(last_end-friday(date)).days//7+1
        if 1<=lag<=8:rec[options]+=v*np.exp(-(lag-1)/3.)
    return rec,total==0

def matrix(geo,training_fips):
    lat=np.radians(pd.to_numeric(geo.INTPTLAT).to_numpy(float))
    lon=np.radians(pd.to_numeric(geo.INTPTLONG).to_numpy(float))
    h=np.sin((lat[:,None]-lat[None,:])/2)**2+np.cos(lat)[:,None]*np.cos(lat)[None,:]*np.sin((lon[:,None]-lon[None,:])/2)**2
    D=2*6371*np.arcsin(np.sqrt(np.clip(h,0,1)))
    p=np.maximum(pd.to_numeric(geo.E_TOTPOP).to_numpy(float)/1e5,1e-9)
    K=((D+10)**-1.5*1e3).astype('float32');np.fill_diagonal(K,0.)
    pa=p**.5
    A=(pa[:,None]*np.exp(-D/100.)).astype('float32');np.fill_diagonal(A,0.)
    analytic=geo.fips.isin(training_fips).to_numpy()
    # IMPORTANT: Retain original panel-only destination denominator for the
    # fitted-panel source columns. For outside source columns, denominator is
    # existing panel destinations + within-source alternative. This is an
    # explicitly panel-anchored extrapolation, not a normalized nationwide flow.
    den=A[analytic,:].sum(axis=0)+pa
    C=A/den[None,:]
    return p,K,C,analytic

def source_of(row,root):
    path=Path(str(row.source_csv))
    if path.exists():return path
    snap=root/'historical_county_snapshots'/'measles_county_all_updates'
    commit=str(row.commit_hash)
    if commit.startswith('simulated_precommit_'):
        m=pd.read_csv(root/'historical_county_snapshots'/'snapshot_manifest.csv')
        m=m[m.source_file=='measles_county_all_updates.csv'].copy()
        m['ts']=pd.to_datetime(m.snapshot_timestamp,format='mixed',utc=True)
        r=m.sort_values('ts').iloc[0]
        path=snap/f'{str(r.snapshot_timestamp)[:10]}_{str(r.commit_hash)[:12]}.csv'
    else:path=snap/f'{str(row.snapshot_timestamp)[:10]}_{commit[:12]}.csv'
    if not path.exists():raise FileNotFoundError(path)
    return path

def rolling_fit_for_snapshot(root, source, last_end, cadence, original_counties, D, model):
    """Fit ORIGINAL 33-state V2 likelihood, using county first-event risk sets.

    Forecast week index W follows the last observed Friday. Weekly origin=W.
    For W < 8, BOTH schedules use all W completed weeks (adaptive startup).
    For W >= 8, four-week origin=8+4*floor((W-8)/4), as in the paper.
    Training labels must precede the chosen origin, never the forecast week.
    """
    from types import SimpleNamespace
    from replay_jhu_commits import build_case_matrix, build_v2_features
    ends = pd.date_range('2025-01-03', last_end, freq='7D')
    W = len(ends)
    if W < 1:
        raise ValueError(f'No completed study weeks by {last_end}; cannot fit from zero observations')
    cw = build_case_matrix(source, original_counties, ends, last_end)
    pop = original_counties.E_TOTPOP.to_numpy(float) / 1e5
    K = (D + 10.0)**(-1.5)*1e3
    np.fill_diagonal(K, 0)
    pa = np.maximum(pop,1e-9)**.5
    A = pa[:,None]*np.exp(-D/100.0)
    np.fill_diagonal(A, 0)
    Pm = A/(A.sum(axis=0)+pa)[None,:]
    v = build_v2_features(original_counties, cw, K, Pm, 3.0)
    M = SimpleNamespace(y=v['y'], P=pop[v['ii']],
        xnc=original_counties.nc.to_numpy(float)[v['ii']]/10,
        xpl=original_counties.plain.to_numpy(float)[v['ii']]/100)
    # Fit ALL early vintages on all history actually available, with no
    # eight-week exclusion. The four-week anchored schedule begins at week 8.
    origin = W if cadence == 1 or W < 8 else 8+((W-8)//4)*4
    rows = np.flatnonzero(v['lab'] & (v['tt'] < origin))
    if not len(rows):raise ValueError('No eligible fitting observations')
    theta, loss = model.fit(M, rows, v['S'], v['C'], model.VAR['V2'])
    return theta, dict(refit_every_weeks=cadence, fit_origin_index=int(origin),
        early_history_adaptive_fit=bool(W < 8),
        completed_weeks=int(W), training_counties=int(len(original_counties)),
        eligible_training_rows=int(len(rows)), first_case_events=int(v['y'][rows].sum()),
        penalized_nll=float(loss), training_end_week=str(ends[origin-1].date()))


# === DASHBOARD-READY EVALUATION (ALL INPUT TIMESTAMPS) ===
"""Out-of-sample dashboard exports for ALL available archived forecast timestamps.

Do not infer locations of unassigned cases as observed outcomes. One source
snapshot may be used to make a one-week-ending-Friday prediction issued after
that forecast week starts. Such predictions are explicitly tagged as partial-
week releases, not described as full-week-ahead predictions.

The headline pooled performance uses one reproducibly selected forecast per
forecast week. Full detail includes EVERY scorable snapshot, including multiple
forecasts for the same target Friday. Bootstrap samples calendar weeks.
"""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PAIRS = (('population','uniform'), ('surveillance','uniform'), ('surveillance','population'))
START_FRIDAY = pd.Timestamp('2025-01-03')


def _seed(*parts):
    return int(hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()[:15],16) % (2**32)


def _cutoff(day):
    return pd.Timestamp(day).tz_localize('UTC') + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)


def _outname(commit):
    return commit if commit.startswith('simulated_precommit_') else commit[:12]


def _quantiles(x):
    x=np.asarray(x,dtype=float)
    x=x[np.isfinite(x)]
    return tuple(np.quantile(x,[.025,.975])) if x.size else (np.nan,np.nan)


def _auc(y,p):
    y=np.asarray(y,dtype=np.uint8)
    return float(roc_auc_score(y,p)) if y.any() and (~y.astype(bool)).any() else np.nan


def _auc_bootstrap(weeks, draws, seed):
    """Paired week-cluster bootstrap for pooled ROC AUC, using tie-aware ranks.

    Each week is one distinct forecast target Friday. For each replicate the
    entire chosen county-week prediction block receives the same multiplicity.
    """
    rng=np.random.default_rng(seed)
    result=np.full((draws,len(PRIORS)),np.nan)
    n=len(weeks)
    if not n:return result
    labels=np.concatenate([w['y'] for w in weeks]).astype(np.int8)
    weekid=np.concatenate([np.full(len(w['y']),i,dtype=np.int32) for i,w in enumerate(weeks)])
    prepared=[]
    for scenario in PRIORS:
        p=np.concatenate([w['p'][scenario] for w in weeks])
        order=np.argsort(p,kind='mergesort')
        sortedp=p[order]
        starts=np.r_[0,np.flatnonzero(sortedp[1:]!=sortedp[:-1])+1]
        prepared.append((weekid[order],labels[order],starts))
    for b in range(draws):
        counts=np.bincount(rng.integers(n,size=n),minlength=n)
        for j,(wids,y,starts) in enumerate(prepared):
            weights=counts[wids]
            pos=np.add.reduceat(weights*y,starts)
            neg=np.add.reduceat(weights*(1-y),starts)
            total_pos=pos.sum();total_neg=neg.sum()
            if total_pos and total_neg:
                result[b,j]=float(np.sum(pos*(np.cumsum(neg)-neg+0.5*neg))/(total_pos*total_neg))
    return result


def _capture_bootstrap(weeks, draws, seed):
    n=len(weeks)
    numer=np.array([[[w['captures'][s][0],w['captures'][s][1]] for s in PRIORS] for w in weeks],dtype=float)
    den=np.array([w['events'] for w in weeks],dtype=float)
    inds=np.random.default_rng(seed).integers(n,size=(draws,n))
    vals=numer[inds].sum(axis=1)
    totals=den[inds].sum(axis=1)
    with np.errstate(divide='ignore',invalid='ignore'):
        return vals / totals[:,None,None]


def _csv_empty_safe(rows,path,columns):
    (pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)).to_csv(path,index=False)


def evaluate_all_timestamps(root, timeline, outroot, geo, training_fips, members, schedules,
                            source_of, load_snapshot, split, friday,
                            bootstrap=2000, auc_bootstrap=300, seed=20261014,
                            scopes='both', outcomes='both'):
    """Score each original snapshot/fit without collapsing 159? input rows.

    The exact number of snapshots is read from the user's all_timeline_summary.
    - retrospective: earliest report week of each county in the latest vintage;
      can include later corrections and does not include Kansas reconstruction.
    - snapshot: first appearance by target-Friday of a county absent in the
      origin archive; requires an ACTUAL later archived file by that Friday.
    For either outcome, eligible counties are those *known at origin* to have
    no county-attributed cases (consistent across the three allocation SAs).
    """
    if bootstrap<2 or auc_bootstrap<2:raise ValueError('Bootstrap replicate counts must be >=2')
    resultdir=outroot/'timestamp_evaluation'
    resultdir.mkdir(parents=True,exist_ok=True)
    t=timeline.copy()
    t['_time']=pd.to_datetime(t.snapshot_timestamp,format='mixed',utc=True)
    t['_last']=pd.to_datetime(t.last_completed_week_end).dt.tz_localize(None).dt.normalize()
    if t['_time'].isna().any() or t['_last'].isna().any():
        raise ValueError('Timeline contains invalid dates')
    t=t.sort_values(['_time','commit_hash'],kind='mergesort').reset_index(drop=True)
    if len(t)==0:raise ValueError('Empty timeline')
    final=t.iloc[-1]
    observed_through=final['_last']
    final_known,_,_=split(load_snapshot(source_of(final,root),observed_through),geo,members)
    first_dates=(final_known.assign(week=final_known['date'].map(friday)).groupby('fips')['week'].min()
                 if len(final_known) else pd.Series(dtype='datetime64[ns]'))
    fips=geo.fips.astype(str).to_numpy()
    states=geo.state.astype(str).to_numpy()
    counties=(geo.NAME.fillna(geo.fips).astype(str).to_numpy() if 'NAME' in geo else fips)
    panel=np.isin(fips,list(training_fips))
    first_week=geo.fips.map(first_dates)
    scopes_to_do={'original_33_state_panel':panel,'all_geographies_exploratory':np.ones(len(geo),dtype=bool)}
    if scopes=='panel':scopes_to_do={'original_33_state_panel':panel}
    elif scopes=='all':scopes_to_do={'all_geographies_exploratory':np.ones(len(geo),dtype=bool)}
    elif scopes!='both':raise ValueError(f'Unknown scopes: {scopes}')
    outcomes_to_do=('retrospective','snapshot') if outcomes=='both' else (outcomes,)
    if any(o not in ('retrospective','snapshot') for o in outcomes_to_do):raise ValueError(outcomes)
    nrows=len(t)
    snap_by_index={};source_cache={}
    def observed(idx, end):
        # Cache by snapshot origin ID + reporting date cutoff, *not* by
        # commit alone: simulated origin data are truncated at different dates.
        key=(idx,str(end))
        if key not in snap_by_index:
            if idx not in source_cache:
                source_cache[idx]=source_of(t.iloc[idx],root)
            frame=load_snapshot(source_cache[idx],end)
            known,_,_=split(frame,geo,members)
            snap_by_index[key]=set(known.fips.astype(str))
        return snap_by_index[key]

    # Use timestamps to identify files genuinely visible by target-Friday.
    sortedtimes=t['_time']
    point=[];paired=[];coverage=[]
    representative={} # per (schedule,outcome,scope,target_week): earliest eligible issued snapshot
    total_scored=0
    detailsfile=resultdir/'county_predictions.csv.gz'
    eventsfile=resultdir/'first_case_events.csv.gz'
    detail_header=True;event_header=True
    with gzip.open(detailsfile,'wt',compresslevel=3,encoding='utf-8') as details, \
         gzip.open(eventsfile,'wt',compresslevel=3,encoding='utf-8') as event_out:
        for idx,origin in t.iterrows():
            issue_time=origin['_time']
            cutoff=origin['_last']
            target=cutoff+pd.Timedelta(days=7)
            week_index=int((target-START_FRIDAY).days//7)
            commit=str(origin.commit_hash)
            dname=_outname(commit)
            # The original forecast inputs are report-date truncated at cutoff.
            # A vintage published after target-Friday cannot predict that week.
            impossible=(issue_time>_cutoff(target))
            incomplete=(issue_time>_cutoff(cutoff))
            invalid=(target<=cutoff or (target-START_FRIDAY).days%7 != 0)
            need_next=(('snapshot' in outcomes_to_do) and not impossible and not invalid)
            nxt=None
            if need_next:
                valid=np.flatnonzero((sortedtimes>issue_time)&(sortedtimes<=_cutoff(target)) & (~t.commit_hash.astype(str).str.startswith('simulated_precommit_')))
                if len(valid):nxt=int(valid[-1])
            current=observed(idx,cutoff) if not impossible and not invalid else set()
            current_risk=~np.isin(fips,list(current))
            start=dict(snapshot_index=idx+1,number_of_input_timestamps=nrows,
                snapshot_timestamp=str(origin.snapshot_timestamp),commit_hash=commit,
                phase=str(origin.get('phase','')),last_completed_week_end=str(cutoff.date()),
                forecast_week_index=week_index,forecast_week_end=str(target.date()),
                days_until_target_end=round((target+pd.Timedelta(days=1)-issue_time.tz_localize(None)).total_seconds()/86400,4),
                full_week_forecast=not incomplete,simulated_precommit=commit.startswith('simulated_precommit_'))
            for sched,_ in schedules:
                paths={s:outroot/dname/sched/s/'county_forecasts.csv' for s in PRIORS}
                missing=[s for s,p in paths.items() if not p.is_file()]
                status=('invalid_week_index' if invalid else
                        'issued_after_target_week' if impossible else
                        'missing_forecasts_'+','.join(missing) if missing else 'ready')
                forecast={}
                probability_remain={}
                if status=='ready':
                    try:
                        for s,p in paths.items():
                            df=pd.read_csv(p,dtype={'fips':'string'})
                            if df.fips.duplicated().any():raise ValueError(f'{p}: duplicate fips')
                            fp=df.set_index(df.fips.str.zfill(5))
                            pp=pd.to_numeric(fp.forecast_probability.reindex(fips),errors='coerce').to_numpy(float)
                            if not np.isfinite(pp).all() or (pp<0).any() or (pp>1).any():
                                raise ValueError(f'{p}: missing or invalid probabilities')
                            forecast[s]=pp
                            if 'probability_still_at_risk' in fp:
                                probability_remain[s]=pd.to_numeric(fp.probability_still_at_risk.reindex(fips),errors='coerce').to_numpy(float)
                            else: probability_remain[s]=np.full(len(geo),np.nan)
                    except (ValueError,KeyError,AttributeError) as exc:
                        status='invalid_forecast_'+str(exc)[:160]
                coverage.append(dict(**start,refit_schedule=sched,status=status,
                                     original_reported_counties=len(current),
                                     future_archive_available=(nxt is not None),
                                     followup_snapshot_timestamp=(str(t.iloc[nxt].snapshot_timestamp) if nxt is not None else ''),
                                     forecast_folder=str(outroot/dname/sched)))
                if status!='ready':continue
                for outcome in outcomes_to_do:
                    if outcome=='retrospective':
                        if target>observed_through:
                            outcome_status='no_retro_final_week'
                        else:
                            observed_y=first_week.eq(target).fillna(False).to_numpy(bool)
                            outcome_status='scored'
                            followup_ts=str(final.snapshot_timestamp)
                    else:
                        if commit.startswith('simulated_precommit_'):
                            outcome_status='simulated_precommit_not_real_snapshot'
                        elif nxt is None:
                            outcome_status='no_new_archive_by_target_friday'
                        else:
                            # Outcome is newly observable county attribution,
                            # not merely report-date labels arriving belatedly.
                            first_new=observed(nxt,target)-current
                            observed_y=np.isin(fips,list(first_new))
                            outcome_status='scored'
                            followup_ts=str(t.iloc[nxt].snapshot_timestamp)
                    for scope,scopemask in scopes_to_do.items():
                        statusbase=dict(**start,refit_schedule=sched,outcome_definition=outcome,
                            scope=scope,observation_status=outcome_status,
                            followup_snapshot_timestamp=(followup_ts if outcome_status=='scored' else ''))
                        if outcome_status!='scored':
                            for s in PRIORS:
                                point.append(dict(**statusbase,scenario=s,at_risk_counties=np.nan,
                                                  first_case_events=np.nan,top10_selected=np.nan,top25_selected=np.nan,
                                                  top10_captured=np.nan,top25_captured=np.nan,top10_capture=np.nan,
                                                  top25_capture=np.nan,auc=np.nan,expected_first_reports=np.nan))
                            continue
                        keep=current_risk & scopemask
                        nf=int(keep.sum())
                        if not nf:continue
                        yy=observed_y[keep]
                        ids=fips[keep]
                        n10=int(np.ceil(nf*0.10));n25=int(np.ceil(nf*0.25))
                        p={s:forecast[s][keep] for s in PRIORS}
                        tie=np.random.default_rng(_seed(seed,commit,issue_time.isoformat(),scope,outcome,week_index)).random(nf)
                        ranks={};top10={};top25={};captures={}
                        for s in PRIORS:
                            ordering=np.lexsort((tie,-p[s]))
                            rk=np.empty(nf,dtype=np.int32)
                            rk[ordering]=np.arange(1,nf+1,dtype=np.int32)
                            ranks[s]=rk
                            top10[s]=rk<=n10
                            top25[s]=rk<=n25
                            captures[s]=(int(np.sum(yy & top10[s])),int(np.sum(yy & top25[s])))
                            point.append(dict(**statusbase,scenario=s,at_risk_counties=nf,
                                first_case_events=int(yy.sum()),top10_selected=n10,top25_selected=n25,
                                top10_captured=captures[s][0],top25_captured=captures[s][1],
                                top10_capture=(captures[s][0]/yy.sum() if yy.any() else np.nan),
                                top25_capture=(captures[s][1]/yy.sum() if yy.any() else np.nan),
                                auc=_auc(yy,p[s]),expected_first_reports=float(np.sum(p[s]))))
                        for s,r in PAIRS:
                            a=_auc(yy,p[s]);b=_auc(yy,p[r]);
                            paired.append(dict(**statusbase,scenario=s,reference=r,
                                top10_captured_difference=captures[s][0]-captures[r][0],
                                top25_captured_difference=captures[s][1]-captures[r][1],
                                top10_capture_difference=((captures[s][0]-captures[r][0])/yy.sum() if yy.any() else np.nan),
                                top25_capture_difference=((captures[s][1]-captures[r][1])/yy.sum() if yy.any() else np.nan),
                                auc_difference=a-b))
                        # Compact WIDE dashboard table: one row per COUNTY per
                        # timestamp x schedule x outcome x scope. Three scenario
                        # probability and rank columns to compare on a map.
                        data=pd.DataFrame(dict(
                            **{k:v for k,v in statusbase.items() if k not in ('observation_status',)},
                            fips=ids,state=states[keep],county_name=counties[keep],
                            observed_first_case=yy.astype('int8'),
                            in_original_panel=panel[keep].astype('int8'),
                            **{f'forecast_probability_{s}':p[s] for s in PRIORS},
                            **{f'rank_{s}':ranks[s] for s in PRIORS},
                            **{f'in_top10_{s}':top10[s].astype('int8') for s in PRIORS},
                            **{f'in_top25_{s}':top25[s].astype('int8') for s in PRIORS},
                            **{f'probability_still_at_risk_{s}':probability_remain[s][keep] for s in PRIORS}))
                        data.to_csv(details,index=False,header=detail_header)
                        detail_header=False
                        hits=data.loc[data.observed_first_case.eq(1)]
                        if len(hits):
                            hits.to_csv(event_out,index=False,header=event_header)
                            event_header=False
                        total_scored+=1
                        # For aggregated metrics, the EARLIEST issued forecast
                        # in each target week is retained. Multiple prediction
                        # origins can have exactly the same observed outcomes.
                        gkey=(sched,outcome,scope,target)
                        prev=representative.get(gkey)
                        if (not commit.startswith('simulated_precommit_')) and (prev is None or issue_time<prev['issued']):
                            representative[gkey]=dict(
                                issued=issue_time,commit=commit,y=yy.astype(np.uint8),p=p,
                                captures=captures,events=int(yy.sum()),nf=nf,
                                forecast_week_index=week_index,
                                forecast_week_end=str(target.date()),
                                full_week_forecast=not incomplete)
            if (idx+1)%25==0 or idx==nrows-1:
                print(f'  evaluated input timestamps: {idx+1}/{nrows}',flush=True)
    # When the endpoint has no events, leave event file with a usable header.
    if event_header:
        pd.DataFrame(columns=['snapshot_timestamp','forecast_week_end','fips','county_name',
                              'observed_first_case','in_top10_uniform','in_top25_uniform']).to_csv(
                                  eventsfile,index=False,compression='gzip')
    if detail_header:detailsfile.unlink(missing_ok=True)
    _csv_empty_safe(point,resultdir/'point_performance.csv',
        ['snapshot_index','snapshot_timestamp','commit_hash','refit_schedule','outcome_definition',
         'scope','scenario','observation_status','first_case_events','top10_captured',
         'top25_captured','top10_capture','top25_capture','auc'])
    _csv_empty_safe(paired,resultdir/'point_paired_differences.csv',
        ['snapshot_index','snapshot_timestamp','commit_hash','refit_schedule','outcome_definition',
         'scope','scenario','reference','top10_capture_difference','top25_capture_difference','auc_difference'])
    _csv_empty_safe(coverage,resultdir/'timestamp_coverage.csv',
        ['snapshot_index','snapshot_timestamp','commit_hash','refit_schedule','status','forecast_week_end'])
    # Headline bootstrap: resample distinct FRIDAY TARGET WEEKS, not the 159?
    # origin timestamps. Repeated origins reporting the same outcome cannot be
    # treated as independent observations, so use earliest-issued prediction.
    groupkeys=sorted(set(k[:3] for k in representative))
    summaries=[];paired_summary=[];representative_rows=[]
    for group in groupkeys:
        groupweeks=sorted([v for k,v in representative.items() if k[:3]==group],
                          key=lambda w:w['forecast_week_index'])
        if not groupweeks:continue
        s,outcome,scope=group
        for w in groupweeks:
            representative_rows.append(dict(refit_schedule=s,outcome_definition=outcome,scope=scope,
                forecast_week_index=w['forecast_week_index'],forecast_week_end=w['forecast_week_end'],
                selected_commit_hash=w['commit'],selected_snapshot_timestamp=str(w['issued']),
                full_week_forecast=w['full_week_forecast'],at_risk_counties=w['nf'],
                first_case_events=w['events']))
        bt=_capture_bootstrap(groupweeks,bootstrap,_seed(seed,*group,'capture'))
        aucbt=_auc_bootstrap(groupweeks,auc_bootstrap,_seed(seed,*group,'auc'))
        observed=sum(w['events'] for w in groupweeks)
        all_y=np.concatenate([w['y'] for w in groupweeks])
        total=np.array([[sum(w['captures'][sc][z] for w in groupweeks) for z in (0,1)] for sc in PRIORS])
        captures=total/observed if observed else np.full_like(total,np.nan,dtype=float)
        aucs={sc:_auc(all_y,np.concatenate([w['p'][sc] for w in groupweeks])) for sc in PRIORS}
        sb=dict(refit_schedule=s,outcome_definition=outcome,scope=scope,
                distinct_evaluated_target_weeks=len(groupweeks),
                input_snapshot_timestamps=nrows,observed_first_case_events=observed,
                bootstrap_unit='distinct forecast target Friday',
                representative_policy='earliest published non-simulated snapshot for each target Friday')
        for j,sc in enumerate(PRIORS):
            c10=_quantiles(bt[:,j,0]);c25=_quantiles(bt[:,j,1]);ca=_quantiles(aucbt[:,j])
            summaries.append(dict(**sb,scenario=sc,
                top10_captured=int(total[j,0]),top25_captured=int(total[j,1]),
                top10_capture=captures[j,0],top10_ci_lower=c10[0],top10_ci_upper=c10[1],
                top25_capture=captures[j,1],top25_ci_lower=c25[0],top25_ci_upper=c25[1],
                pooled_auc=aucs[sc],auc_ci_lower=ca[0],auc_ci_upper=ca[1],
                capture_bootstrap_valid=int(np.isfinite(bt[:,j,0]).sum()),
                auc_bootstrap_valid=int(np.isfinite(aucbt[:,j]).sum())))
        for left,right in PAIRS:
            i=PRIORS.index(left);j=PRIORS.index(right)
            d10=bt[:,i,0]-bt[:,j,0];d25=bt[:,i,1]-bt[:,j,1]
            dauc=aucbt[:,i]-aucbt[:,j]
            c10=_quantiles(d10);c25=_quantiles(d25);ca=_quantiles(dauc)
            paired_summary.append(dict(**sb,scenario=left,reference=right,
                top10_difference=captures[i,0]-captures[j,0],
                top10_ci_lower=c10[0],top10_ci_upper=c10[1],
                top25_difference=captures[i,1]-captures[j,1],
                top25_ci_lower=c25[0],top25_ci_upper=c25[1],
                pooled_auc_difference=aucs[left]-aucs[right],
                auc_ci_lower=ca[0],auc_ci_upper=ca[1]))
    _csv_empty_safe(representative_rows,resultdir/'representative_week_selection.csv',
                    ['refit_schedule','outcome_definition','scope','forecast_week_index',
                     'forecast_week_end','selected_snapshot_timestamp','selected_commit_hash'])
    _csv_empty_safe(summaries,resultdir/'aggregate_performance_and_95pct_CI.csv',
                    ['refit_schedule','outcome_definition','scope','scenario','top10_capture',
                     'top10_ci_lower','top10_ci_upper','top25_capture','top25_ci_lower',
                     'top25_ci_upper','pooled_auc','auc_ci_lower','auc_ci_upper'])
    _csv_empty_safe(paired_summary,resultdir/'aggregate_paired_differences_and_95pct_CI.csv',
                    ['refit_schedule','outcome_definition','scope','scenario','reference',
                     'top10_difference','top25_difference','pooled_auc_difference'])
    metadata=dict(
        n_input_timestamps=nrows,n_completed_scoring_blocks=total_scored,
        n_cadences=len(schedules),scenarios=list(PRIORS),
        target_horizon='Next Friday after last_completed_week_end of each input snapshot',
        issue_time='Actual snapshot publication time, often after the target week has begun',
        full_week_forecast='True only if publication timestamp <= end-of-day cutoff Friday',
        per_timestamp_auc='Within-snapshot, across counties at risk and with observable county-attributed labels; undefined for zero first-case events',
        data_export='One wide row per county / prediction timestamp / cadence / outcome / scope, with p, rank, in_top10, in_top25 for each allocation scenario',
        outcomes=dict(
            retrospective='First county-attributed report in FINAL archived dataset, dated to forecast target Friday; later revisions possible; NO Kansas fill reconstruction.',
            snapshot='County is absent from origin snapshot but first appears in a genuinely newer archive published no later than target Friday; cannot score if no newer archive.'),
        unknown_cases='Assigned county is unobserved ground truth and is NOT treated as a true first-case label.',
        geographic_scopes=list(scopes_to_do),
        risk_set='Same observed county-attributed at-risk set as known at the forecast origin across all three allocation scenarios',
        masks='Predictions already marginalize over imputed earlier-case status; known county cases are excluded from the observed at-risk evaluation set',
        repeated_snapshots='All scorable snapshots preserved in per-point and county files; they are NOT independent forecast weeks.',
        simulated_vintage_policy='Synthetic precommit forecasts may be scored retrospectively with an explicit simulated_precommit flag, but are excluded from main aggregate bootstrap and do not receive purported real-time snapshot outcome labels.',
        aggregate_policy='For each distinct target week retain earliest published scorable NON-SIMULATED timestamp; use week-cluster paired bootstrap.',
        bootstrap_capture_replicates=bootstrap,bootstrap_auc_replicates=auc_bootstrap,
        no_events='Top-fraction capture and ROC AUC are not defined when no observed first-case county appears.',
        cautions=['Snapshot evaluation is unavailable with no later observed archive by that target Friday.',
            'Retrospective evaluation relies on final-file county attribution, with hindsight.',
            'Original script may generate simulated precommit vintages, not true as-of histories.',
            'A forecast issued after the previous Friday is a partial-week forecast, not a strict full-week-ahead forecast.',
            'Not the main paper exact Kansas reconstructed outcomes, and raw probabilities are not historically recalibrated.',
            'Nationwide denominator for PCS is the original script\'s panel-anchored extrapolation.',
            'Excluded-state counties may be incompletely reported; absence of a county-attributed event may not mean no case.'],
        latest_final_outcome_snapshot=str(final.snapshot_timestamp),
        latest_completed_week=str(observed_through.date()),random_seed=seed)
    (resultdir/'evaluation_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f'Timestamp evaluation: {nrows} input origins, {total_scored} scored blocks, '
          f'{len(point)} scenario rows; see {resultdir}',flush=True)
    return pd.DataFrame(point)


# === PARALLEL SNAPSHOT FORECAST FITTING ===
# These worker functions live in a named importable .py module so that Windows
# multiprocessing works when the script is launched with IPython %run.
_WORKER = None


def _initialize_forecast_worker(root_str, draws, seed, overwrite, schedule):
    """Load the moderately large county arrays ONCE per process, not per task."""
    global _WORKER
    import sys
    root=Path(root_str)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    sys.path.insert(0,str(root/'code'))
    sys.path.insert(0,str(root))
    # Avoid multiplying BLAS threads by the number of worker processes.
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        os.environ['OPENBLAS_NUM_THREADS']='1'
        os.environ['OMP_NUM_THREADS']='1'
        os.environ['MKL_NUM_THREADS']='1'
    import model
    geo=pd.read_pickle(root/'final'/'national.pkl').copy()
    geo['fips']=fips(geo.fips)
    geo=geo.drop_duplicates('fips').reset_index(drop=True)
    static=root/'final'/'ks_latest'
    if not static.exists():static=root/'ks_latest'
    train=pd.read_pickle(static/'c.pkl').copy().reset_index(drop=True)
    train['fips']=fips(train.fips)
    D=np.load(static/'D.npy').astype(float)
    if D.shape!=(len(train),len(train)):
        raise ValueError('Original training D matrix and county panel disagree')
    training_fips=set(train.fips)
    if not training_fips.issubset(set(geo.fips)):
        raise ValueError('Training FIPS absent from national geography')
    if not {'E_TOTPOP','INTPTLAT','INTPTLONG','state','nc','plain'}.issubset(geo):
        raise ValueError('National geography lacks required predictors')
    pop,K,C,analytic=matrix(geo,training_fips)
    _WORKER=dict(root=root,geo=geo,train=train,D=D,model=model,
        pop=pop,K=K,C=C,analytic=analytic,
        xnc=pd.to_numeric(geo.nc).fillna(0).to_numpy(float)/10,
        xpl=pd.to_numeric(geo.plain).fillna(0).to_numpy(float)/100,
        members=region_members(root,geo),
        lookup={f:i for i,f in enumerate(geo.fips)},
        outroot=root/'latent_county_sa_rolling',
        draws=int(draws),seed=int(seed),overwrite=bool(overwrite),schedule=schedule)


def _run_one_forecast_snapshot(task):
    """Return one snapshot's result rows. Write forecasts to unique folders."""
    if _WORKER is None:
        raise RuntimeError('Forecast worker was not initialized')
    from types import SimpleNamespace
    x=_WORKER
    index,total,row=task
    r=SimpleNamespace(**row)
    commit=str(r.commit_hash)
    last=pd.Timestamp(r.last_completed_week_end).normalize()
    source=source_of(r,x['root'])
    reports=load_snapshot(source,last)
    geo=x['geo'];train=x['train'];D=x['D'];model=x['model']
    known,ambiguous,audit=split(reports,geo,x['members'])
    dirname=_outname(commit)
    base=x['outroot']/dirname
    base.mkdir(parents=True,exist_ok=True)
    audit.to_csv(base/'allocation_audit_all_priors.csv',index=False)
    bad=audit.status.str.startswith('SKIP') if len(audit) else pd.Series([],dtype=bool)
    if bad.any():audit.loc[bad].to_csv(base/'UNALLOCATED_REPORTS.csv',index=False)
    summaries=[]
    for sched,cadence in x['schedule']:
        sched_dir=base/sched
        sched_dir.mkdir(parents=True,exist_ok=True)
        n_completed=len(pd.date_range('2025-01-03',last,freq='7D'))
        if not x['overwrite'] and (sched_dir/'parameters.csv').exists() and all(
                (sched_dir/prior/'county_forecasts.csv').exists() and
                (sched_dir/prior/'metadata.json').exists() for prior in PRIORS):
            print(f'[{index}/{total}] {dirname} {sched}: REUSING complete prior fit '
                  f'(completed history={n_completed} weeks)',flush=True)
            (sched_dir/'SKIPPED.json').unlink(missing_ok=True)
            for prior in PRIORS:
                summaries.append(dict(commit_hash=commit,phase=str(getattr(r,'phase','')),
                    snapshot_timestamp=str(r.snapshot_timestamp),refit_schedule=sched,
                    scenario=prior,folder=str(sched_dir/prior),status='reused'))
            continue
        print(f'[{index}/{total}] {dirname} {sched}: fitting ORIGINAL panel '
              f'(completed history={n_completed} weeks)',flush=True)
        # Early weeks 1-7 ARE FIT, not skipped. Genuine data/model errors
        # propagate and are visibly reported in the parent process.
        theta,fitinfo=rolling_fit_for_snapshot(x['root'],source,last,cadence,train,D,model)
        print(f'[{index}/{total}] {dirname} {sched}: fitted at week '
              f'{fitinfo["fit_origin_index"]} with {fitinfo["first_case_events"]} observed '
              'first-case training events',flush=True)
        (sched_dir/'SKIPPED.json').unlink(missing_ok=True)
        pd.DataFrame({'parameter':PAR_NAMES,'estimate':theta}).to_csv(sched_dir/'parameters.csv',index=False)
        lm,ld,lc,alpha,dn,dp=theta
        for prior in PRIORS:
            directory=sched_dir/prior
            directory.mkdir(parents=True,exist_ok=True)
            file=directory/'county_forecasts.csv'
            if file.exists() and not x['overwrite']:
                # Reuse only when present, with unchanged user-requested semantics.
                summaries.append(dict(commit_hash=commit,phase=str(getattr(r,'phase','')),
                    snapshot_timestamp=str(r.snapshot_timestamp),refit_schedule=sched,
                    scenario=prior,folder=str(directory),status='reused'))
                continue
            local_seed=int(hashlib.sha256(f'{commit}|{sched}|{prior}|{x["seed"]}'.encode()).hexdigest()[:15],16)%(2**32)
            rng=np.random.default_rng(local_seed)
            n=len(geo);draws=x['draws']
            R=np.empty((n,draws),dtype=np.float32)
            risk=np.empty((n,draws),dtype=bool)
            for j in range(draws):
                R[:,j],risk[:,j]=recency_and_status(geo,known,ambiguous,rng,prior,last,x['lookup'],x['pop'])
            scenarios=np.empty((n,draws),dtype=np.float32)
            for j in range(0,draws,32):
                sl=slice(j,min(j+32,draws))
                S=x['K']@R[:,sl]
                Z=x['C']@R[:,sl]
                hazard=(np.exp(dn*x['xnc']+dp*x['xpl'])*x['pop']**alpha)[:,None]*(np.exp(lm)+np.exp(ld)*S)+np.exp(lc)*Z
                scenarios[:,sl]=(-np.expm1(-np.maximum(hazard,0)))*risk[:,sl]
            marginal=scenarios.mean(axis=1)
            low,high=np.quantile(scenarios,[.05,.95],axis=1)
            remain=risk.mean(axis=1)
            conditional=np.divide(marginal,remain,out=np.full(n,np.nan),where=remain>0)
            pred=pd.DataFrame(dict(fips=geo.fips,state=geo.state,
                county_name=geo.NAME if 'NAME' in geo else geo.fips,
                panel_status=np.where(x['analytic'],'included_training_panel','excluded_out_of_panel'),
                scenario=prior,refit_schedule=sched,forecast_probability=marginal,
                conditional_probability_given_at_risk=conditional,
                probability_still_at_risk=remain,probability_already_reported=1-remain,
                confirmed_previous_case=remain==0,lower_q05=low,upper_q95=high))
            pred['risk_rank']=np.nan
            mask=x['analytic'] & (remain>0)
            pred.loc[mask,'risk_rank']=pred.loc[mask,'forecast_probability'].rank(ascending=False,method='first')
            # Atomic replacement avoids partially written file being reused.
            tmp=file.with_suffix('.tmp.csv')
            pred.to_csv(tmp,index=False)
            os.replace(tmp,file)
            audit.to_csv(directory/'allocation_audit.csv',index=False)
            metadata=dict(commit_hash=commit,phase=str(getattr(r,'phase','')),
                snapshot_timestamp=str(r.snapshot_timestamp),last_completed_week_end=str(last.date()),
                scenario=prior,refit_schedule=sched,draws=draws,seed=local_seed,
                fit=fitinfo,source_csv=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                n_ambiguous_records=len(ambiguous),
                unallocated_cases=int(audit.loc[bad,'cases'].sum()) if len(audit) else 0,
                training='Original 33-state panel, observed county-attributed cases only',
                case_rule='A case removes its county from later first-event risk sets, but remains an incidence source in its reporting week and the following eight-week exposure window',
                probability='Mean across draws of [at-risk indicator × DG–PCS first-report probability]',
                note='Three allocation priors share fitted DG–PCS V2 coefficients. Early-origin adaptive fitting uses all currently available weeks when W < 8.')
            (directory/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
            summaries.append(dict(commit_hash=commit,phase=str(getattr(r,'phase','')),
                snapshot_timestamp=str(r.snapshot_timestamp),refit_schedule=sched,
                scenario=prior,folder=str(directory),status='ok'))
    return index,summaries


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(r'C:\Users\nj7786\Downloads\MeaslesUS'))
    ap.add_argument('--draws',type=int,default=300)
    ap.add_argument('--seed',type=int,default=20261014)
    ap.add_argument('--overwrite',action='store_true')
    ap.add_argument('--cadences',choices=['both','weekly','four_week'],default='both')
    ap.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1),
                    help='Parallel process count; 1 disables multiprocessing. Each worker loads its own county matrices.')
    ap.add_argument('--evaluation-only',action='store_true',help='Evaluate existing timestamp forecast CSVs; do not refit')
    ap.add_argument('--no-evaluation',action='store_true',help='Only fit and save original forecasts')
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--auc-bootstrap',type=int,default=300)
    ap.add_argument('--eval-scopes',choices=['both','panel','all'],default='both')
    ap.add_argument('--eval-outcomes',choices=['both','retrospective','snapshot'],default='both')
    args,_=ap.parse_known_args()
    if args.draws<2:raise ValueError('Use at least two draws')
    if args.workers<1:raise ValueError('Use at least one worker')
    if args.bootstrap<2 or args.auc_bootstrap<2:raise ValueError('Use >=2 bootstrap replicates')
    root=args.root
    replay=root/'jhu_commit_replay_v2'
    timeline=pd.read_csv(replay/'all_timeline_summary.csv',dtype={'commit_hash':'string'})
    timeline['_time']=pd.to_datetime(timeline.snapshot_timestamp,format='mixed',utc=True)
    timeline=timeline.sort_values(['_time','commit_hash']).reset_index(drop=True)
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    sys.path.insert(0,str(root/'code'))
    sys.path.insert(0,str(root))
    geo=pd.read_pickle(root/'final'/'national.pkl').copy()
    geo['fips']=fips(geo.fips)
    geo=geo.drop_duplicates('fips').reset_index(drop=True)
    static=root/'final'/'ks_latest'
    if not static.exists(): static=root/'ks_latest'
    train=pd.read_pickle(static/'c.pkl').copy().reset_index(drop=True)
    train['fips']=fips(train.fips)
    training_fips=set(train.fips)
    if not training_fips.issubset(set(geo.fips)):
        raise ValueError('Training FIPS absent from national geography')
    members=region_members(root,geo)
    outroot=root/'latent_county_sa_rolling'
    outroot.mkdir(exist_ok=True)
    schedule=[('weekly',1),('four_week',4)]
    if args.cadences!='both':schedule=[v for v in schedule if v[0]==args.cadences]
    summaries=[]
    failures=[]
    if not args.evaluation_only:
        # Existing per-commit directory format is kept for compatibility with
        # the dashboard evaluator. Prevent races and silent output collisions.
        names=[_outname(str(h)) for h in timeline.commit_hash]
        if len(set(names))!=len(names):
            dup=pd.Series(names).loc[pd.Series(names).duplicated(keep=False)].unique().tolist()
            raise ValueError(f'Non-unique snapshot output directories in timeline: {dup[:8]}. '
                             'Cannot safely preserve every timestamp using commit-based paths.')
        records=[(i,len(timeline),{k:v for k,v in row.items() if k != '_time'})
                 for i,row in enumerate(timeline.to_dict('records'),start=1)]
        if args.workers == 1:
            _initialize_forecast_worker(str(root),args.draws,args.seed,args.overwrite,schedule)
            for record in records:
                try:
                    _,result=_run_one_forecast_snapshot(record)
                    summaries.extend(result)
                except Exception as exc:
                    failures.append(dict(snapshot_index=record[0],commit_hash=record[2]['commit_hash'],
                                         error=f'{type(exc).__name__}: {exc}'))
                    print(f'[{record[0]}/{len(timeline)}] FAILED: {exc}',flush=True)
        else:
            # `%run` on Windows cannot pickle worker callbacks defined as
            # __main__; import THIS source file under its proper module name.
            module=importlib.import_module(Path(__file__).stem)
            print(f'Parallelizing {len(records)} snapshot tasks with {args.workers} processes '
                  '(one source-matrix setup per worker).',flush=True)
            with ProcessPoolExecutor(max_workers=args.workers,
                    initializer=module._initialize_forecast_worker,
                    initargs=(str(root),args.draws,args.seed,args.overwrite,schedule)) as pool:
                futures={pool.submit(module._run_one_forecast_snapshot,record):record for record in records}
                ordered={}
                for future in as_completed(futures):
                    record=futures[future]
                    try:
                        index,result=future.result()
                        ordered[index]=result
                        print(f'Completed [{index}/{len(timeline)}], {len(result)} scenario outputs',flush=True)
                    except Exception as exc:
                        failures.append(dict(snapshot_index=record[0],commit_hash=record[2]['commit_hash'],
                            error=f'{type(exc).__name__}: {exc}'))
                        print(f'[{record[0]}/{len(timeline)}] FAILED: {exc}',flush=True)
                for index in sorted(ordered):summaries.extend(ordered[index])
        pd.DataFrame(summaries,columns=['commit_hash','phase','snapshot_timestamp',
            'refit_schedule','scenario','folder','status']).to_csv(outroot/'all_scenario_summary.csv',index=False)
        pd.DataFrame(failures,columns=['snapshot_index','commit_hash','error']).to_csv(
            outroot/'failed_snapshot_fits.csv',index=False)
    if not args.no_evaluation:
        evaluate_all_timestamps(root,timeline,outroot,geo,training_fips,members,
            schedule,source_of,load_snapshot,split,friday,
            bootstrap=args.bootstrap,auc_bootstrap=args.auc_bootstrap,seed=args.seed,
            scopes=args.eval_scopes,outcomes=args.eval_outcomes)
    print('DONE:',outroot,'entries:',len(summaries),'failures:',len(failures),flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} snapshot fit(s) failed. See '
                           f'{outroot / "failed_snapshot_fits.csv"} for explicit errors.')

if __name__=='__main__':
    main()
