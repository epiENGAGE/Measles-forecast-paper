"""Two-phase JHU latent-county allocation sensitivity analysis (DG-PCS V2).

Uses EXISTING per-vintage fitted 33-state coefficients; does not refit them.
The three priors (uniform, population, surveillance-informed) are alternative
allocation/sensitivity models, NOT separately re-estimated hazard coefficients.
See README_LATENT_SA.txt for design, missingness assumptions and run commands.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Abbreviations needed for ambiguous source records where location_id is 0/NA.
STATE_NAMES = """Alabama:AL|Alaska:AK|Arizona:AZ|Arkansas:AR|California:CA|Colorado:CO|Connecticut:CT|Delaware:DE|District of Columbia:DC|Florida:FL|Georgia:GA|Hawaii:HI|Idaho:ID|Illinois:IL|Indiana:IN|Iowa:IA|Kansas:KS|Kentucky:KY|Louisiana:LA|Maine:ME|Maryland:MD|Massachusetts:MA|Michigan:MI|Minnesota:MN|Mississippi:MS|Missouri:MO|Montana:MT|Nebraska:NE|Nevada:NV|New Hampshire:NH|New Jersey:NJ|New Mexico:NM|New York:NY|North Carolina:NC|North Dakota:ND|Ohio:OH|Oklahoma:OK|Oregon:OR|Pennsylvania:PA|Rhode Island:RI|South Carolina:SC|South Dakota:SD|Tennessee:TN|Texas:TX|Utah:UT|Vermont:VT|Virginia:VA|Washington:WA|West Virginia:WV|Wisconsin:WI|Wyoming:WY"""
STATE_MAP = dict(x.split(':') for x in STATE_NAMES.split('|'))
PARAMS = ['log_baseline','log_gravity','log_care_flow','population_exponent','noncitizen_effect','plain_effect']
PRIORS = ('uniform', 'population', 'surveillance')


def clean_fips(s):
    return s.astype('string').str.replace(r'\.0$', '', regex=True).str.zfill(5)


def parse_date_col(s):
    return pd.to_datetime(s, format='mixed', errors='coerce', utc=True).dt.tz_convert(None).dt.normalize()


def candidate_catalog(root, all_counties):
    """Optional region->FIPS membership table. No geographic region guessing."""
    p = root / 'latent_region_membership.csv'
    if not p.exists():
        pd.DataFrame(columns=['location_name', 'fips']).to_csv(p, index=False)
        print('Created optional region membership template:', p, flush=True)
        return {}
    x = pd.read_csv(p, dtype={'fips':'string'})
    if x.empty:
        return {}
    if not {'location_name','fips'}.issubset(x.columns):
        raise ValueError('latent_region_membership.csv needs columns: location_name,fips')
    valid = set(all_counties.fips)
    x['fips'] = clean_fips(x.fips)
    invalid = x.loc[~x.fips.isin(valid), 'fips'].tolist()
    if invalid:
        raise ValueError(f'Region membership contains unknown FIPS: {invalid[:12]}')
    return {str(k).strip().lower(): set(v.fips) for k,v in x.groupby(x.location_name.str.strip().str.lower())}


def load_rows(csv_path, cutoff):
    a = pd.read_csv(csv_path, dtype={'location_id':'string'})
    required={'date','value','location_name','location_id'}
    if not required.issubset(a.columns):
        raise ValueError(f'Missing columns: {required-set(a.columns)} in {csv_path}')
    a['date'] = parse_date_col(a.date)
    a['value'] = pd.to_numeric(a.value, errors='coerce')
    a = a.loc[a.date.notna() & (a.date <= cutoff) & a.value.gt(0)].copy()
    if not np.all(np.isclose(a.value, np.round(a.value))):
        raise ValueError('Non-integer case count encountered; multinomial allocation requires integer counts')
    a['value']=a.value.astype(int)
    return a


def split_reports(a, c, membership, allow_region_fallback):
    valid=set(c.fips)
    code=clean_fips(a.location_id)
    names=a.location_name.fillna('').astype(str).str.strip()
    region_pattern=r'(?i)\b(region|district|area|upstate|central|northern|southern|eastern|western|northwest|southwest|northeast|southeast)\b'
    region_names=names.str.contains(region_pattern,regex=True)
    # A geographically vague label remains vague even if it carries a valid
    # county-style FIPS (e.g. Louisiana Region 1 coded as Orleans Parish).
    exact=code.isin(valid) & (code != "40109") & ~region_names
    definite=a.loc[exact].copy()
    definite['fips']=code.loc[exact]
    ambiguous=[]
    audit=[]
    for idx,r in a.loc[~exact].iterrows():
        name=str(r.location_name).strip()
        if str(code.loc[idx])=='40109':
            audit.append(dict(location_name=name, state='OK',date=str(r.date.date()),cases=int(r.value),status='SKIP_ANOMALOUS_40109',candidates=0))
            continue
        key=name.lower()
        state_full=name.rsplit(',',1)[-1].strip()
        state=STATE_MAP.get(state_full)
        if state is None:
            audit.append(dict(location_name=name, state='', date=str(r.date.date()), cases=int(r.value), status='SKIP_UNKNOWN_STATE', candidates=0))
            continue
        st=c[c.state==state]
        if st.empty:
            audit.append(dict(location_name=name, state=state,date=str(r.date.date()),cases=int(r.value),status='SKIP_NO_COUNTIES',candidates=0))
            continue
        if key in membership:
            options=st[st.fips.isin(membership[key])].index.to_numpy(dtype=int)
            source='region_membership_csv'
        elif bool(region_names.loc[idx]):
            if allow_region_fallback:
                options=st.index.to_numpy(dtype=int)
                source='REGION_FALLBACK_WHOLE_STATE'
            else:
                options=np.array([],dtype=int)
                source='SKIP_REGION_NEEDS_MEMBERSHIP'
        else:
            options=st.index.to_numpy(dtype=int)
            source='whole_state_unknown_county'
        audit.append(dict(location_name=name,state=state,date=str(r.date.date()),cases=int(r.value),status=source,candidates=len(options)))
        if len(options):
            ambiguous.append((int(idx),name,r.date,int(r.value),options,source))
    return definite, ambiguous, pd.DataFrame(audit)


def precompute(c, panel_fips, gamma=1.5, a=0.5, rho=100):
    # Dense cross-distance arrays exist only once; forecast iterations index
    # just nonzero source columns. Matrix destinations and sources are ALL US
    # county rows, but PCS denominators include only training-panel counties
    # plus source's own within-county alternative, avoiding expansion of the
    # original model's source->destination choice set.
    lat=np.radians(pd.to_numeric(c.INTPTLAT).to_numpy(float))
    lon=np.radians(pd.to_numeric(c.INTPTLONG).to_numpy(float))
    h=np.sin((lat[:,None]-lat[None,:])/2)**2 + np.cos(lat)[:,None]*np.cos(lat)[None,:]*np.sin((lon[:,None]-lon[None,:])/2)**2
    D=2*6371*np.arcsin(np.sqrt(np.clip(h,0,1)))
    np.fill_diagonal(D,0)
    P=np.maximum(pd.to_numeric(c.E_TOTPOP).to_numpy(float)/1e5, 1e-10)
    pa=P**a
    K=((D+10)**(-gamma)*1e3).astype('float32')
    np.fill_diagonal(K,0)
    A=(pa[:,None]*np.exp(-D/rho)).astype('float32')
    np.fill_diagonal(A,0)
    analytic=np.array([f in panel_fips for f in c.fips])
    den=A[analytic,:].sum(axis=0).astype(float)+pa
    C=(A / den[None,:]).astype('float32')
    del A,D
    return P,K,C,analytic


def scenario_probability(c,P,K,C,th,counts,last_end, tau, random_assignments=None):
    # counts contains confirmed case observations plus imputed observations.
    # recency uses preceding eight Friday-ended surveillance weeks only.
    # Empty allocation tables may carry object-typed dates. Normalize both
    # sources before concatenation so .dt arithmetic never sees object dtype.
    counts = counts.copy()
    counts['date'] = pd.to_datetime(counts['date'], format='mixed', errors='raise', utc=True).dt.tz_convert(None).dt.normalize()
    if random_assignments is None or random_assignments.empty:
        all_reports = counts
    else:
        random_assignments = random_assignments.copy()
        random_assignments['date'] = pd.to_datetime(
            random_assignments['date'], format='mixed', errors='raise', utc=True
        ).dt.tz_convert(None).dt.normalize()
        all_reports = pd.concat((counts, random_assignments), ignore_index=True)
    last_end = pd.Timestamp(last_end).tz_localize(None).normalize()
    ix={f:i for i,f in enumerate(c.fips)}
    total=np.zeros(len(c),dtype=float)
    recent=np.zeros(len(c),dtype=float)
    if len(all_reports):
        ind=all_reports.fips.map(ix)
        ok=ind.notna()
        rows=all_reports.loc[ok]
        jj=ind.loc[ok].to_numpy(int)
        val=rows.value.to_numpy(float)
        np.add.at(total,jj,val)
        # Week lag 1 = ending last_end; lag 8 = 7 weeks earlier.
        # Dates are assigned to a Friday-ending reporting week.
        delta=(last_end - rows['date']).dt.days.to_numpy(dtype=int)
        lag=np.floor_divide(delta,7)+1
        inside=(lag>=1)&(lag<=8)
        np.add.at(recent,jj[inside],val[inside]*np.exp(-(lag[inside]-1)/tau))
    sources=np.flatnonzero(recent>0)
    S=(K[:,sources]@recent[sources]) if len(sources) else np.zeros(len(c))
    Z=(C[:,sources]@recent[sources]) if len(sources) else np.zeros(len(c))
    xnc=(pd.to_numeric(c.nc,errors='coerce').fillna(0).to_numpy(float)/10)
    xpl=(pd.to_numeric(c.plain,errors='coerce').fillna(0).to_numpy(float)/100)
    lm,lk1,lk2,alpha,dn,dp=th
    hazard=np.exp(dn*xnc+dp*xpl)*P**alpha*(np.exp(lm)+np.exp(lk1)*S)+np.exp(lk2)*Z
    p=-np.expm1(-hazard)
    return np.clip(p,0,1),total==0


def sample_allocation(rng, records, c, prior, observed_counts):
    """Multinomially allocate each dated report; case count is conserved."""
    chunks=[]
    # Surveillance prior: for each report, only earlier KNOWN county cases
    # contribute to candidate probabilities (smoothed to avoid zero weights).
    hist_cache={}
    for _,name,date,n,options,source in records:
        if prior=='uniform':
            wt=np.ones(len(options))
        elif prior=='population':
            wt=np.maximum(c.iloc[options].E_TOTPOP.to_numpy(float),1.)
        else:
            subset=c.iloc[options]
            if date not in hist_cache:
                earlier=observed_counts.loc[observed_counts.date<date]
                hist_cache[date]=earlier.groupby('fips').value.sum()
            hist=hist_cache[date]
            wt=1.0+subset.fips.map(hist).fillna(0).to_numpy(float)
            wt*=np.sqrt(np.maximum(subset.E_TOTPOP.to_numpy(float),1.))
        wt=wt/wt.sum()
        allocation=rng.multinomial(n,wt)
        for j,m in zip(options,allocation):
            if m: chunks.append((c.fips.iloc[j],date,int(m)))
    return pd.DataFrame(chunks,columns=['fips','date','value'])


def run(args):
    root=Path(args.root)
    replay=root/'jhu_commit_replay_v2'
    tpath=replay/'all_timeline_summary.csv'
    if not tpath.exists():
        raise FileNotFoundError(f'Run your prior two-phase backfill first: {tpath}')
    timeline=pd.read_csv(tpath,dtype={'commit_hash':'string'})
    needed={'commit_hash','snapshot_timestamp','forecast_week_end','last_completed_week_end','source_csv'}
    if not needed.issubset(timeline.columns):
        raise ValueError(f'Timeline missing: {needed-set(timeline.columns)}')
    timeline['_sort_ts']=pd.to_datetime(timeline.snapshot_timestamp, format='mixed', utc=True)
    timeline=timeline.sort_values('_sort_ts').drop(columns='_sort_ts').reset_index(drop=True)
    static=root/'final'
    panel_dir=static/'ks_latest'
    if not panel_dir.exists(): panel_dir=root/'ks_latest'
    training=pd.read_pickle(panel_dir/'c.pkl')
    national=pd.read_pickle(static/'national.pkl')
    national=national.copy()
    national['fips']=clean_fips(national.fips)
    national=national.drop_duplicates('fips').reset_index(drop=True)
    training_fips=set(clean_fips(training.fips))
    require=['fips','state','E_TOTPOP','INTPTLAT','INTPTLONG','nc','plain']
    if not all(k in national.columns for k in require):
        raise ValueError(f'National geography missing columns {set(require)-set(national.columns)}')
    print('Computing national exposure matrices once ...',flush=True)
    P,K,C,is_analytic=precompute(national,training_fips)
    region_membership=candidate_catalog(root,national)
    dest=root/'latent_county_sa'
    dest.mkdir(exist_ok=True)
    report=[]
    for no,r in enumerate(timeline.itertuples(index=False),1):
        commit=str(r.commit_hash)
        # The canonical original replay directory, independent of Windows path in metadata.
        existing=replay / (f'{str(r.snapshot_timestamp)[:10]}_{commit[:12]}' if not commit.startswith('simulated_precommit_') else commit)
        if not existing.exists() and hasattr(r,'folder'):
            existing=Path(r.folder)
        parfile=existing/'parameters.csv'
        if not parfile.exists():
            print(f'[{no}] skipping missing {parfile}',flush=True);continue
        par=pd.read_csv(parfile).set_index('parameter')['estimate']
        if not all(k in par.index for k in PARAMS):
            print(f'[{no}] skipping malformed parameters: {parfile}',flush=True);continue
        th=par.loc[PARAMS].to_numpy(float)
        date=pd.Timestamp(r.last_completed_week_end).normalize()
        folder=dest/commit[:12] if not commit.startswith('simulated_precommit_') else dest/commit
        folder.mkdir(exist_ok=True)
        src=Path(str(r.source_csv))
        if not src.exists():
            # Source CSV may be rooted in a different computer; resolve via history.
            src=(root/'historical_county_snapshots'/'measles_county_all_updates'/
                 f'{str(r.snapshot_timestamp)[:10]}_{commit[:12]}.csv')
            if commit.startswith('simulated_precommit_'):
                ss=pd.read_csv(root/'historical_county_snapshots'/'snapshot_manifest.csv')
                ss=ss[ss.source_file=='measles_county_all_updates.csv'].copy()
                ss['when']=pd.to_datetime(ss.snapshot_timestamp,format='mixed',utc=True)
                f=ss.sort_values('when').iloc[0]
                src=root/'historical_county_snapshots'/'measles_county_all_updates'/f'{str(f.snapshot_timestamp)[:10]}_{str(f.commit_hash)[:12]}.csv'
        if not src.exists():
            print(f'[{no}] skipping missing source {src}',flush=True);continue
        data=load_rows(src,date)
        exact,records,audit=split_reports(data,national,region_membership,args.allow_region_fallback)
        known=exact[['fips','date','value']].copy()
        audit.to_csv(folder/'allocation_audit_all_priors.csv',index=False)
        # deterministic seed per vintage + model assumption, independent of run order
        for prior in PRIORS:
            out=folder/prior
            if (out/'county_forecasts.csv').exists() and not args.overwrite:
                report.append(dict(commit_hash=commit,phase=getattr(r,'phase',''),scenario=prior,folder=str(out),status='reused'))
                continue
            out.mkdir(exist_ok=True)
            all_p=np.empty((args.draws,len(national)),dtype='float32')
            all_risk=np.empty((args.draws,len(national)),dtype='bool')
            seed=int(hashlib.sha256((commit+'|'+prior+'|'+str(args.seed)).encode()).hexdigest()[:15],16)%(2**32)
            rng=np.random.default_rng(seed)
            for k in range(args.draws):
                alloc=sample_allocation(rng,records,national,prior,known)
                p,at_risk=scenario_probability(national,P,K,C,th,known,date,3.,alloc)
                all_p[k]=p
                all_risk[k]=at_risk
            marginal=(all_p*all_risk).mean(axis=0)
            atprob=all_risk.mean(axis=0)
            conditional=np.divide(marginal,atprob,out=np.full_like(marginal,np.nan,dtype=float),where=atprob>0)
            poss=all_p*all_risk
            q05,q95=np.quantile(poss,[.05,.95],axis=0)
            # 'mean_probability' is probability of next-week first report
            # integrated over uncertainty about whether the county had a prior report.
            pred=pd.DataFrame(dict(fips=national.fips, state=national.state,
                county_name=national.NAME if 'NAME' in national else national.fips,
                panel_status=np.where(is_analytic,'included_training_panel','excluded_out_of_panel'),
                scenario=prior,forecast_probability=marginal,
                conditional_probability_given_at_risk=conditional,
                probability_still_at_risk=atprob,
                probability_already_reported=1-atprob,
                lower_q05=q05,upper_q95=q95))
            # Only included training-panel counties enter an analytic-panel risk rank.
            mask=(is_analytic)&(atprob>0)
            pred['risk_rank']=np.nan
            pred.loc[mask,'risk_rank']=pred.loc[mask,'forecast_probability'].rank(ascending=False,method='first')
            pred.to_csv(out/'county_forecasts.csv',index=False)
            shutil.copy2(parfile,out/'parameters.csv')
            audit.to_csv(out/'allocation_audit.csv',index=False)
            meta=dict(commit_hash=commit,phase=getattr(r,'phase',''),prior=prior,draws=args.draws,
                seed=seed,source_csv=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                training_parameters_from=str(parfile),last_completed_week_end=str(date.date()),
                n_known_reports=len(known),n_ambiguous_report_rows=len(records),
                n_unallocated_report_rows=int(audit.status.str.startswith('SKIP').sum()) if len(audit) else 0,
                n_unallocated_cases=int(audit.loc[audit.status.str.startswith('SKIP'),'cases'].sum()) if len(audit) else 0,
                meaning='Out-of-panel prediction with fixed original fitted coefficients, marginal over case allocation and first-report risk set.',
                prior_definition=({'uniform':'equal county probability','population':'proportional to resident population','surveillance':'sqrt(population) * (1 + earlier known county cases), not fitted posterior'}[prior]),
                probability_intervals='Monte Carlo 5th/95th percentiles across location-allocation draws, not confidence intervals',
                lag_weeks=8,tau=3.,gamma=1.5,pcs_alpha=.5,pcs_rho=100.,
                region_fallback=args.allow_region_fallback)
            (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
            report.append(dict(commit_hash=commit,phase=getattr(r,'phase',''),scenario=prior,
                               folder=str(out),status='fitted',ambiguous_case_rows=len(records)))
        pd.DataFrame(report).to_csv(dest/'all_scenario_summary.csv',index=False)
        print(f'[{no}/{len(timeline)}] {commit[:12]}: allocated {len(records)} ambiguous rows; saved {len(PRIORS)} priors',flush=True)
    print('DONE:',dest)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default=r'C:\Users\nj7786\Downloads\MeaslesUS')
    ap.add_argument('--draws',type=int,default=200)
    ap.add_argument('--seed',type=int,default=20261013)
    ap.add_argument('--overwrite',action='store_true')
    ap.add_argument('--allow-region-fallback',action='store_true')
    args,_=ap.parse_known_args()
    if args.draws < 2: raise ValueError('--draws must be >= 2')
    run(args)
