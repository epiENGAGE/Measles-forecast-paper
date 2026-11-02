"""Nationwide latent-allocation sensitivity with ORIGINAL V2 rolling fitting.

Run from Jupyter:
%run "C:/Users/nj7786/Downloads/MeaslesUS/code/run_latent_sa_rolling_PROPER.py" --draws 300 --overwrite

Training coefficients: newly estimated original-panel DG-PCS V2 fits on weekly or 4-week origins; out-of-panel
cases NEVER contribute to estimation. Each prior changes the UNKNOWN location
of cases, not the fitted underlying hazard model. This is deliberately a
conditional, fixed-coefficient sensitivity analysis, NOT independently refitted
latent-variable likelihoods. See README for limitations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

STATES = dict(x.split(':') for x in "Alabama:AL|Alaska:AK|Arizona:AZ|Arkansas:AR|California:CA|Colorado:CO|Connecticut:CT|Delaware:DE|District of Columbia:DC|Florida:FL|Georgia:GA|Hawaii:HI|Idaho:ID|Illinois:IL|Indiana:IN|Iowa:IA|Kansas:KS|Kentucky:KY|Louisiana:LA|Maine:ME|Maryland:MD|Massachusetts:MA|Michigan:MI|Minnesota:MN|Mississippi:MS|Missouri:MO|Montana:MT|Nebraska:NE|Nevada:NV|New Hampshire:NH|New Jersey:NJ|New Mexico:NM|New York:NY|North Carolina:NC|North Dakota:ND|Ohio:OH|Oklahoma:OK|Oregon:OR|Pennsylvania:PA|Rhode Island:RI|South Carolina:SC|South Dakota:SD|Tennessee:TN|Texas:TX|Utah:UT|Vermont:VT|Virginia:VA|Washington:WA|West Virginia:WV|Wisconsin:WI|Wyoming:WY".split('|'))
PAR_NAMES=['log_baseline','log_gravity','log_care_flow','population_exponent','noncitizen_effect','plain_effect']
PRIORS=['uniform','population','surveillance']

class InsufficientTrainingHistory(ValueError):
    """Expected pre-training vintage; skip rather than crash or invent coefficients."""
    pass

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

def rolling_fit_for_snapshot(root, source, last_end, cadence, original_counties, D, model,
                             min_training_weeks=8):
    """Fit ORIGINAL 33-state V2 likelihood, using county first-event risk sets.

    Forecast week index W follows the last observed Friday. Weekly origin=W;
    4-week origin=8+4*floor((W-8)/4), matching original model's TS=8 anchor.
    Training labels must be strictly before origin, not merely before forecast.
    """
    from types import SimpleNamespace
    from replay_jhu_commits import build_case_matrix, build_v2_features
    ends = pd.date_range('2025-01-03', last_end, freq='7D')
    W = len(ends)
    if W < min_training_weeks:
        raise InsufficientTrainingHistory(
            f'Only {W} completed weeks; need >= {min_training_weeks} for a valid first fitting origin'
        )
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
    # Like model.rolling(): fit at 8, 12, 16 ... for 4-week blocks.
    origin = W if cadence == 1 else 8+((W-8)//4)*4
    if origin < 8:raise ValueError('Too early for the original rolling fit schedule')
    rows = np.flatnonzero(v['lab'] & (v['tt'] < origin))
    if not len(rows):raise ValueError('No eligible fitting observations')
    theta, loss = model.fit(M, rows, v['S'], v['C'], model.VAR['V2'])
    return theta, dict(refit_every_weeks=cadence, fit_origin_index=int(origin),
        completed_weeks=int(W), training_counties=int(len(original_counties)),
        eligible_training_rows=int(len(rows)), first_case_events=int(v['y'][rows].sum()),
        penalized_nll=float(loss), training_end_week=str(ends[origin-1].date()))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(r'C:\Users\nj7786\Downloads\MeaslesUS'))
    ap.add_argument('--draws',type=int,default=300)
    ap.add_argument('--seed',type=int,default=20261014)
    ap.add_argument('--overwrite',action='store_true')
    ap.add_argument('--cadences',choices=['both','weekly','four_week'],default='both')
    args,_=ap.parse_known_args()
    if args.draws<2:raise ValueError('Use at least two draws')
    root=args.root
    replay=root/'jhu_commit_replay_v2'
    timeline=pd.read_csv(replay/'all_timeline_summary.csv',dtype={'commit_hash':'string'})
    timeline['_time']=pd.to_datetime(timeline.snapshot_timestamp,format='mixed',utc=True)
    timeline=timeline.sort_values(['_time','commit_hash']).reset_index(drop=True)
    import sys
    sys.path.insert(0,str(root/'code'))
    sys.path.insert(0,str(root))
    import model
    geo=pd.read_pickle(root/'final'/'national.pkl').copy()
    geo['fips']=fips(geo.fips)
    geo=geo.drop_duplicates('fips').reset_index(drop=True)
    static=root/'final'/'ks_latest'
    if not static.exists(): static=root/'ks_latest'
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
    print('Building national exposure matrices once ...',flush=True)
    pop,K,C,analytic=matrix(geo,training_fips)
    xnc=pd.to_numeric(geo.nc).fillna(0).to_numpy(float)/10
    xpl=pd.to_numeric(geo.plain).fillna(0).to_numpy(float)/100
    members=region_members(root,geo)
    lookup={f:i for i,f in enumerate(geo.fips)}
    outroot=root/'latent_county_sa_rolling'
    outroot.mkdir(exist_ok=True)
    schedule=[('weekly',1),('four_week',4)]
    if args.cadences!='both':schedule=[v for v in schedule if v[0]==args.cadences]
    summaries=[]
    for index,r in enumerate(timeline.itertuples(index=False),1):
        commit=str(r.commit_hash)
        last=pd.Timestamp(r.last_completed_week_end).normalize()
        source=source_of(r,root)
        reports=load_snapshot(source,last)
        known,ambiguous,audit=split(reports,geo,members)
        dirname=commit if commit.startswith('simulated_precommit_') else commit[:12]
        base=outroot/dirname
        base.mkdir(parents=True,exist_ok=True)
        audit.to_csv(base/'allocation_audit_all_priors.csv',index=False)
        bad=audit.status.str.startswith('SKIP') if len(audit) else pd.Series([],dtype=bool)
        if bad.any():audit.loc[bad].to_csv(base/'UNALLOCATED_REPORTS.csv',index=False)
        for sched,cadence in schedule:
            sched_dir=base/sched
            sched_dir.mkdir(parents=True,exist_ok=True)
            print(f'[{index}/{len(timeline)}] {dirname} {sched}: fitting ORIGINAL panel',flush=True)
            try:
                theta,fitinfo=rolling_fit_for_snapshot(root,source,last,cadence,train,D,model)
            except InsufficientTrainingHistory as exc:
                reason = str(exc)
                print(f'  SKIPPED (insufficient history): {reason}', flush=True)
                # Leave the early vintage visible in audit, but never invent a forecast.
                (sched_dir/'SKIPPED.json').write_text(json.dumps({
                    'commit_hash':commit,
                    'snapshot_timestamp':str(r.snapshot_timestamp),
                    'refit_schedule':sched,
                    'status':'skipped_insufficient_training_history',
                    'reason':reason,
                    'first_fittable_week_index':8
                },indent=2),encoding='utf-8')
                for prior in PRIORS:
                    summaries.append(dict(commit_hash=commit,
                        phase=str(getattr(r,'phase','')),
                        snapshot_timestamp=str(r.snapshot_timestamp),
                        refit_schedule=sched, scenario=prior,
                        folder='',status='skipped_insufficient_training_history'))
                pd.DataFrame(summaries).to_csv(outroot/'all_scenario_summary.csv',index=False)
                continue
            pd.DataFrame({'parameter':PAR_NAMES,'estimate':theta}).to_csv(sched_dir/'parameters.csv',index=False)
            lm,ld,lc,alpha,dn,dp=theta
            # Known case locations are fixed. Ambiguous reports are drawn under each prior.
            for prior in PRIORS:
                directory=sched_dir/prior
                directory.mkdir(parents=True,exist_ok=True)
                file=directory/'county_forecasts.csv'
                if file.exists() and not args.overwrite:
                    summaries.append(dict(commit_hash=commit,phase=str(getattr(r,'phase','')),
                      refit_schedule=sched,scenario=prior,folder=str(directory),status='reused'))
                    continue
                seed=int(hashlib.sha256(f'{commit}|{sched}|{prior}|{args.seed}'.encode()).hexdigest()[:15],16)%(2**32)
                rng=np.random.default_rng(seed)
                R=np.empty((len(geo),args.draws),dtype=np.float32)
                risk=np.empty((len(geo),args.draws),dtype=bool)
                for j in range(args.draws):
                    R[:,j],risk[:,j]=recency_and_status(geo,known,ambiguous,rng,prior,last,lookup,pop)
                scenarios=np.empty((len(geo),args.draws),dtype=np.float32)
                for j in range(0,args.draws,32):
                    sl=slice(j,min(j+32,args.draws))
                    S=K@R[:,sl]
                    Z=C@R[:,sl]
                    hazard=(np.exp(dn*xnc+dp*xpl)*pop**alpha)[:,None]*(np.exp(lm)+np.exp(ld)*S)+np.exp(lc)*Z
                    scenarios[:,sl]=(-np.expm1(-np.maximum(hazard,0)))*risk[:,sl]
                marginal=scenarios.mean(axis=1)
                low,high=np.quantile(scenarios,[.05,.95],axis=1)
                remain=risk.mean(axis=1)
                conditional=np.divide(marginal,remain,out=np.full(len(geo),np.nan),where=remain>0)
                pred=pd.DataFrame(dict(fips=geo.fips,state=geo.state,
                    county_name=geo.NAME if 'NAME' in geo else geo.fips,
                    panel_status=np.where(analytic,'included_training_panel','excluded_out_of_panel'),
                    scenario=prior,refit_schedule=sched,forecast_probability=marginal,
                    conditional_probability_given_at_risk=conditional,
                    probability_still_at_risk=remain, probability_already_reported=1-remain,
                    confirmed_previous_case=remain==0,lower_q05=low,upper_q95=high))
                # Ranking applies only where risk is defined; panel-only ranking remains separate.
                pred['risk_rank']=np.nan
                mask=analytic & (remain>0)
                pred.loc[mask,'risk_rank']=pred.loc[mask,'forecast_probability'].rank(ascending=False,method='first')
                pred.to_csv(file,index=False)
                audit.to_csv(directory/'allocation_audit.csv',index=False)
                metadata=dict(commit_hash=commit,phase=str(getattr(r,'phase','')),
                    snapshot_timestamp=str(r.snapshot_timestamp),last_completed_week_end=str(last.date()),
                    scenario=prior,refit_schedule=sched,draws=args.draws,seed=seed,
                    fit=fitinfo,source_csv=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    n_ambiguous_records=len(ambiguous),
                    unallocated_cases=int(audit.loc[bad,'cases'].sum()) if len(audit) else 0,
                    training='Original 33-state panel, observed county-attributed cases only',
                    case_rule='A case removes its county from later first-event risk sets, but remains an incidence source in its reporting week and the following eight-week exposure window',
                    probability='Mean across draws of [at-risk indicator × DG–PCS first-report probability]',
                    note='Three priors share a fitted DG–PCS coefficient vector because imputed excluded-state cases are intentionally omitted from training. Not three independently trained likelihood models.')
                (directory/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
                summaries.append(dict(commit_hash=commit,phase=str(getattr(r,'phase','')),
                    snapshot_timestamp=str(r.snapshot_timestamp),refit_schedule=sched,
                    scenario=prior,folder=str(directory),status='ok'))
        pd.DataFrame(summaries).to_csv(outroot/'all_scenario_summary.csv',index=False)
    print('DONE:',outroot,'entries:',len(summaries))

if __name__=='__main__':
    main()
