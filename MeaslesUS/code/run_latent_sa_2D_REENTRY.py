"""Two-dimensional measles sensitivity analysis: county allocation × episode re-entry.

Compatible with the existing project and the supplied
run_latent_sa_rolling_ALL_TIMESTAMPS_PARALLEL.py (put both in code/).

Columns: A=absorbing first event, B=4 local consecutive case-free weeks,
C=8 local consecutive case-free weeks, D=4 consecutive case-free weeks
in the county plus all counties within TWO county-adjacency edges.
Rows: uniform, population, surveillance allocation of unknown-county reports.
The DG-PCS V2 hazard and structural parameters are unchanged. Coefficients
are refit on observed original-panel episode outcomes for each re-entry rule;
unknown-county assignments change prediction exposures and risk state, NOT
training labels or coefficients (conditional location sensitivity).

Every input timestamp is processed. Parallel independent snapshot fits.
No 8-week fitting minimum; 4-week anchored schedule starts in week 8.

Usage:
%run "C:/Users/nj7786/Downloads/MeaslesUS/code/run_latent_sa_2D_REENTRY.py" --draws 300 --workers 4

Census 2025 county adjacency:
https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2025.txt
Pass --adjacency path/to/county_adjacency2025.txt, or script attempts a
one-time download into the project root if no file exists.
"""
import argparse
import gzip
import importlib
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, eye
from sklearn.metrics import roc_auc_score

try:
    import run_latent_sa_rolling_ALL_TIMESTAMPS_PARALLEL as base
except ImportError as exc:
    raise ImportError('Put run_latent_sa_rolling_ALL_TIMESTAMPS_PARALLEL.py beside this file') from exc

RULES=('A_never','B_local4','C_local8','D_neighborhood4_hops2')
PRIORS=tuple(base.PRIORS)
CENSUS_ADJ_URL='https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2025.txt'
START=pd.Timestamp('2025-01-03')
_W=None


def _seed(*parts):
    return int(hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()[:15],16)%(2**32)


def _ensure_adjacency(root, supplied):
    paths=[Path(supplied)] if supplied else [root/'county_adjacency2025.txt',Path(__file__).parent/'county_adjacency2025.txt']
    for p in paths:
        if p.is_file() and p.stat().st_size>100:return p
    if supplied:
        raise FileNotFoundError(f'Adjacency file was not found: {supplied}')
    p=root/'county_adjacency2025.txt'
    print(f'Fetching Census county adjacency once: {CENSUS_ADJ_URL}',flush=True)
    try:
        with urllib.request.urlopen(CENSUS_ADJ_URL,timeout=40) as remote, open(p.with_suffix('.download'),'wb') as f:
            shutil.copyfileobj(remote,f)
        os.replace(p.with_suffix('.download'),p)
    except Exception as exc:
        p.with_suffix('.download').unlink(missing_ok=True)
        raise RuntimeError('Could not download official Census county adjacency. Download manually from '
                           f'{CENSUS_ADJ_URL} and save as {p}, or pass --adjacency PATH.') from exc
    return p


def _neighbors_2hop(geo, path):
    """Sparse 0/1 matrix including self and counties at graph distance <=2."""
    raw=pd.read_csv(path,sep='|',header=None,dtype='string',encoding='latin1',on_bad_lines='skip')
    if raw.shape[1]<4:
        raise ValueError(f'{path}: expected Census pipe-delimited GEOIDs in columns 2 and 4')
    src=raw.iloc[:,1].str.strip().str.replace(r'\.0$','',regex=True).str.zfill(5)
    dst=raw.iloc[:,3].str.strip().str.replace(r'\.0$','',regex=True).str.zfill(5)
    fmap={str(f):i for i,f in enumerate(geo.fips)}
    ii=src.map(fmap);jj=dst.map(fmap)
    valid=ii.notna()&jj.notna()&(ii!=jj)
    n=len(geo)
    if valid.sum()<n or valid.sum()<5000:
        # Small artificial datasets are allowed by checking shared FIPS coverage.
        overlap=int(src.isin(fmap).sum())
        if overlap<max(2,int(n*.5)):
            raise ValueError(f'Adjacency file {path} barely overlaps geographic FIPS ({overlap} matches)')
    i=ii[valid].to_numpy(dtype=int);j=jj[valid].to_numpy(dtype=int)
    A=csr_matrix((np.ones(len(i),dtype=np.int8),(i,j)),shape=(n,n))
    A=(A+A.T).astype(bool).astype(np.int8)
    A.setdiag(0);A.eliminate_zeros()
    I=eye(n,format='csr',dtype=np.int8)
    one=(I+A).astype(bool).astype(np.int16)
    two=(one@one).astype(bool).astype(np.int8)
    two.sort_indices()
    print(f'County graph: {n} nodes, {A.nnz//2} adjacency edges, '
          f'{two.nnz} directed <=2-hop connections (including self)',flush=True)
    return two


def _observed_weekly(known, lookup, W, n):
    """Build county × week NON-IMPUTED report count matrix, ignoring pre-study dates."""
    cw=np.zeros((n,W),dtype=np.int32)
    if W<=0 or len(known)==0:return cw
    dates=pd.to_datetime(known.date).map(base.friday)
    w=((dates-START).dt.days//7).to_numpy(dtype=int)
    j=np.array([lookup.get(str(f),-1) for f in known.fips],dtype=int)
    v=known.value.to_numpy(dtype=int)
    ok=(j>=0)&(w>=0)&(w<W)
    np.add.at(cw,(j[ok],w[ok]),v[ok])
    return cw


def _all_eligibility(cw,nearby):
    """Eligibility before EACH week, computed without that week's observations.

    never-infected counties always remain eligible. After a county event,
    re-entry occurs after complete quiet weeks. Reporting during exclusion
    renews the clock; neighborhood cases renew only rule D's clock.
    """
    n,W=cw.shape
    eligible={r:np.empty((n,W),dtype=bool) for r in RULES}
    previously=np.zeros(n,dtype=bool)
    last_self=np.full(n,-10**7,dtype=np.int32)
    last_near=np.full(n,-10**7,dtype=np.int32)
    near=(nearby@((cw>0).astype(np.int32)))>0 if W else np.zeros((n,0),dtype=bool)
    for t in range(W):
        eligible['A_never'][:,t]=~previously
        eligible['B_local4'][:,t]=(~previously)|((t-1-last_self)>=4)
        eligible['C_local8'][:,t]=(~previously)|((t-1-last_self)>=8)
        eligible['D_neighborhood4_hops2'][:,t]=(~previously)|((t-1-last_near)>=4)
        present=cw[:,t]>0
        last_self[present]=t
        last_near[near[:,t]]=t
        previously|=present
    return eligible


def _forecast_eligibility(cw,nearby):
    """Eligibility at next week W, based only on weeks 0,...,W-1."""
    n,W=cw.shape
    previous=(cw>0).any(axis=1)
    last=np.where(cw>0,np.arange(W)[None,:],-10000000).max(axis=1) if W else np.full(n,-10000000)
    near_4=(nearby@((cw[:,max(0,W-4):W]>0).any(axis=1).astype(np.int32)))>0
    return {
        'A_never':~previous,
        'B_local4':(~previous)|((W-1-last)>=4),
        'C_local8':(~previous)|((W-1-last)>=8),
        'D_neighborhood4_hops2':(~previous)|(~near_4)
    }


def _recurrent_fit(root,source,last, cadence,train,D,model, rule, national_known,geo,neighbors):
    """Refit DG-PCS V2 with observed recurring episode risk sets and labels.

    Explicitly builds exposure for EVERY county-week, even after its first event.
    This is essential because original build_v2_features can exclude such rows.
    """
    from replay_jhu_commits import build_case_matrix
    ends=pd.date_range(START,last,freq='7D')
    W=len(ends)
    if W<1:raise ValueError('No completed study weeks')
    orig_cw=np.asarray(build_case_matrix(source,train,ends,last),dtype=np.float64)
    if orig_cw.shape!=(len(train),W):
        raise ValueError(f'Original panel case matrix shape {orig_cw.shape}; expected {(len(train),W)}')
    # National OBSERVED reports can affect the neighborhood clock, including
    # known counties outside the 33-state training panel. They NEVER enter
    # parameter estimation or spatial hazard exposure estimation for the panel.
    if rule=='D_neighborhood4_hops2':
        lookup={f:i for i,f in enumerate(geo.fips)}
        nat=_observed_weekly(national_known,lookup,W,len(geo))
        nat_elig=_all_eligibility(nat,neighbors)[rule]
        ids=pd.Index(geo.fips).get_indexer(train.fips)
        if (ids<0).any():raise ValueError('Training FIPS not present in national geography')
        elig=nat_elig[ids]
    else:
        elig=_all_eligibility(orig_cw,eye(len(train),format='csr',dtype=np.int8))[rule]
    # Original paper's model exposures for all panel rows. Each week uses
    # strictly earlier weekly reported case counts. This is not the original
    # build_v2_features at-risk-only output, which can omit repeat rows.
    n=len(train)
    pop=np.maximum(train.E_TOTPOP.to_numpy(dtype=float)/1e5,1e-9)
    K=(D+10.)**(-1.5)*1e3
    np.fill_diagonal(K,0)
    pa=pop**.5
    A=pa[:,None]*np.exp(-D/100.)
    np.fill_diagonal(A,0)
    C=A/(A.sum(axis=0)+pa)[None,:]
    rec=np.zeros((n,W),dtype=np.float64)
    for lag in range(1,9):
        if lag<W:
            rec[:,lag:]+=orig_cw[:,:W-lag]*np.exp(-(lag-1)/3.)
    S=K@rec
    F=C@rec
    # Week-major row order, same schema expected by original model.fit.
    ii=np.tile(np.arange(n,dtype=np.int32),W)
    tt=np.repeat(np.arange(W,dtype=np.int32),n)
    y=(orig_cw.T.reshape(-1)>0).astype(np.int8)
    rows=np.flatnonzero(elig.T.reshape(-1))
    origin=W if cadence==1 or W<8 else 8+((W-8)//4)*4
    rows=rows[tt[rows]<origin]
    M=SimpleNamespace(y=y, P=pop[ii],
        xnc=train.nc.to_numpy(dtype=float)[ii]/10.,
        xpl=train.plain.to_numpy(dtype=float)[ii]/100.)
    theta,loss=model.fit(M,rows,S.T.reshape(-1),F.T.reshape(-1),model.VAR['V2'])
    return np.asarray(theta,dtype=float),dict(rule=rule,completed_weeks=W,
        fit_origin_index=origin,training_rows=len(rows),episode_events=int(y[rows].sum()),
        first_events_ever=int(((orig_cw>0)&_all_eligibility(orig_cw,eye(n,format='csr',dtype=np.int8))['A_never']).sum()),
        penalized_nll=float(loss),training_end_week=str(ends[origin-1].date()),
        national_observed_counties_used_only_for_neighborhood_clock=(rule=='D_neighborhood4_hops2'))


def _draw_history(known,ambiguous,prior,pop,geo,lookup,W,rng):
    cw=_observed_weekly(known,lookup,W,len(geo))
    for name,date,count,options,source in ambiguous:
        if prior=='uniform':w=np.ones(len(options))
        elif prior=='population':w=pop[options].copy()
        else:
            # Match original surveillance-informed heuristic: only KNOWN
            # reports dated STRICTLY earlier than ambiguous record.
            earlier=known.loc[known.date<date].groupby('fips').value.sum() if len(known) else pd.Series(dtype=float)
            z=np.array([earlier.get(geo.fips.iloc[j],0.) for j in options])
            w=np.sqrt(pop[options])*(1+z)
        w=np.maximum(w,1e-12);w=w/w.sum()
        counts=rng.multinomial(int(count),w)
        widx=int((base.friday(date)-START).days//7)
        if 0<=widx<W:np.add.at(cw,(options,np.full(len(options),widx)),counts)
    return cw


def _exposure_current(cw):
    W=cw.shape[1]
    rec=np.zeros(len(cw),dtype=np.float32)
    for lag in range(1,min(W,8)+1):
        rec+=cw[:,W-lag]*np.exp(-(lag-1)/3.)
    return rec


def _worker_setup(root_str,adj_path,draws,seed,overwrite,schedules,reuse_original):
    global _W
    root=Path(root_str)
    sys.path[:0]=[str(Path(__file__).resolve().parent),str(root/'code'),str(root)]
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
    import model
    geo=pd.read_pickle(root/'final'/'national.pkl').copy()
    geo['fips']=base.fips(geo.fips)
    geo=geo.drop_duplicates('fips').reset_index(drop=True)
    static=root/'final'/'ks_latest'
    if not static.exists():static=root/'ks_latest'
    train=pd.read_pickle(static/'c.pkl').copy().reset_index(drop=True)
    train['fips']=base.fips(train.fips)
    D=np.load(static/'D.npy').astype(float)
    if D.shape!=(len(train),len(train)):
        raise ValueError('Original panel D.npy and c.pkl disagree')
    if not set(train.fips).issubset(set(geo.fips)):
        raise ValueError('Training panel contains counties outside national geography')
    pop,K,C,analytic=base.matrix(geo,set(train.fips))
    _W=dict(root=root,geo=geo,train=train,D=D,model=model,pop=pop,K=K,C=C,analytic=analytic,
        neighbors=_neighbors_2hop(geo,adj_path),
        xnc=pd.to_numeric(geo.nc).fillna(0).to_numpy(float)/10.,
        xpl=pd.to_numeric(geo.plain).fillna(0).to_numpy(float)/100.,
        lookup={f:i for i,f in enumerate(geo.fips)},
        membership=base.region_members(root,geo),draws=int(draws),seed=int(seed),
        overwrite=overwrite,schedules=schedules,reuse_original=reuse_original,
        output=root/'latent_county_sa_rolling_2d')


def _worker_one(task):
    x=_W
    i,n,row=task
    r=SimpleNamespace(**row)
    commit=str(r.commit_hash)
    last=pd.Timestamp(r.last_completed_week_end).normalize()
    W=len(pd.date_range(START,last,freq='7D'))
    source=base.source_of(r,x['root'])
    reports=base.load_snapshot(source,last)
    known,ambiguous,audit=base.split(reports,x['geo'],x['membership'])
    out=x['output']/base._outname(commit)
    out.mkdir(parents=True,exist_ok=True)
    audit.to_csv(out/'allocation_audit.csv',index=False)
    source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    results=[]
    for sched,cadence in x['schedules']:
        folder=out/sched
        def fits_complete():
            for rule in RULES:
                for prior in PRIORS:
                    file=folder/rule/prior/'county_forecasts.csv'
                    meta=folder/rule/prior/'metadata.json'
                    if not file.is_file() or not meta.is_file():return False
                    try:
                        m=json.loads(meta.read_text())
                        if (int(m['draws'])!=x['draws'] or m.get('source_sha256')!=source_sha
                            or int(m['seed'])!=_seed(commit,sched,prior,x['seed'])):
                            return False
                    except (ValueError,KeyError,TypeError,OSError):return False
            return True
        if not x['overwrite'] and fits_complete():
            print(f'[{i}/{n}] {commit[:18]} {sched}: reusing all 12 forecasts',flush=True)
            results.extend(dict(commit_hash=commit,snapshot_timestamp=str(r.snapshot_timestamp),
                                refit_schedule=sched,reentry_rule=rule,scenario=prior,status='reused')
                           for rule in RULES for prior in PRIORS)
            continue
        print(f'[{i}/{n}] {commit[:18]} {sched}: refitting re-entry outcomes (history {W} weeks)',flush=True)
        fits={}
        # A is read from the original timestamp-run, preserving original V2
        # forecast semantics; otherwise fit the original coefficient model.
        orig=x['root']/'latent_county_sa_rolling'/base._outname(commit)/sched
        reuse_A=False
        if x['reuse_original'] and (orig/'parameters.csv').exists():
            try:
                params=pd.read_csv(orig/'parameters.csv').estimate.to_numpy(dtype=float)
                if len(params)==6 and np.isfinite(params).all():
                    valid=True
                    for prior in PRIORS:
                        md=json.loads((orig/prior/'metadata.json').read_text())
                        valid &= (int(md['draws'])==x['draws'] and
                                  int(md['seed'])==_seed(commit,sched,prior,x['seed']) and
                                  md.get('source_sha256')==source_sha and
                                  (orig/prior/'county_forecasts.csv').is_file())
                    if valid:
                        fits['A_never']=(params,dict(reused_original_fit=True))
                        reuse_A=True
            except (OSError,KeyError,ValueError,TypeError):pass
        if not reuse_A:
            fits['A_never']=base.rolling_fit_for_snapshot(
                x['root'],source,last,cadence,x['train'],x['D'],x['model'])
        for rule in RULES[1:]:
            fits[rule]=_recurrent_fit(x['root'],source,last,cadence,x['train'],x['D'],
                                      x['model'],rule,known,x['geo'],x['neighbors'])
        for rule,(theta,fitinfo) in fits.items():
            pdir=folder/rule
            pdir.mkdir(parents=True,exist_ok=True)
            pd.DataFrame({'parameter':base.PAR_NAMES,'estimate':theta}).to_csv(pdir/'parameters.csv',index=False)
            (pdir/'fit_metadata.json').write_text(json.dumps(fitinfo,indent=2),encoding='utf-8')
        ngeo=len(x['geo']);nd=x['draws']
        for prior in PRIORS:
            if reuse_A:
                target=folder/'A_never'/prior
                target.mkdir(parents=True,exist_ok=True)
                shutil.copy2(orig/prior/'county_forecasts.csv',target/'county_forecasts.csv')
                orig_md=json.loads((orig/prior/'metadata.json').read_text())
                orig_md.update(reentry_rule='A_never',reused_existing_original=True)
                (target/'metadata.json').write_text(json.dumps(orig_md,indent=2),encoding='utf-8')
            # Identical allocations across re-entry rules, not independent draws.
            to_predict=RULES[1:] if reuse_A else RULES
            rng=np.random.default_rng(_seed(commit,sched,prior,x['seed']))
            R=np.empty((ngeo,nd),dtype=np.float32)
            risk={rule:np.empty((ngeo,nd),dtype=bool) for rule in to_predict}
            for k in range(nd):
                hist=_draw_history(known,ambiguous,prior,x['pop'],x['geo'],x['lookup'],W,rng)
                R[:,k]=_exposure_current(hist)
                eligible=_forecast_eligibility(hist,x['neighbors'])
                for rule in to_predict:risk[rule][:,k]=eligible[rule]
            predicted={rule:np.empty((ngeo,nd),dtype=np.float32) for rule in to_predict}
            for k in range(0,nd,32):
                sl=slice(k,min(k+32,nd))
                S=x['K']@R[:,sl]
                F=x['C']@R[:,sl]
                for rule in to_predict:
                    lm,ld,lc,alpha,dn,dp=fits[rule][0]
                    hazard=(np.exp(dn*x['xnc']+dp*x['xpl'])*x['pop']**alpha)[:,None]*(np.exp(lm)+np.exp(ld)*S)+np.exp(lc)*F
                    predicted[rule][:,sl]=(-np.expm1(-np.maximum(hazard,0)))*risk[rule][:,sl]
            for rule in to_predict:
                directory=folder/rule/prior
                directory.mkdir(parents=True,exist_ok=True)
                probs=predicted[rule]
                remain=risk[rule].mean(axis=1)
                mean=probs.mean(axis=1)
                lo,hi=np.quantile(probs,[.05,.95],axis=1)
                cond=np.divide(mean,remain,out=np.full(ngeo,np.nan),where=remain>0)
                pred=pd.DataFrame(dict(fips=x['geo'].fips,state=x['geo'].state,
                    county_name=x['geo'].NAME if 'NAME' in x['geo'] else x['geo'].fips,
                    panel_status=np.where(x['analytic'],'included_training_panel','excluded_out_of_panel'),
                    reentry_rule=rule,scenario=prior,refit_schedule=sched,
                    forecast_probability=mean,conditional_probability_given_at_risk=cond,
                    probability_still_at_risk=remain,probability_not_eligible=1-remain,
                    lower_q05=lo,upper_q95=hi))
                mask=x['analytic']&(remain>0)
                pred['risk_rank']=np.nan
                pred.loc[mask,'risk_rank']=pred.loc[mask,'forecast_probability'].rank(
                    ascending=False,method='first')
                path=directory/'county_forecasts.csv'
                tmp=directory/'county_forecasts.tmp.csv'
                pred.to_csv(tmp,index=False)
                os.replace(tmp,path)
                (directory/'metadata.json').write_text(json.dumps(dict(
                    commit_hash=commit,snapshot_timestamp=str(r.snapshot_timestamp),
                    last_completed_week_end=str(last.date()),reentry_rule=rule,
                    scenario=prior,refit_schedule=sched,draws=nd,
                    seed=_seed(commit,sched,prior,x['seed']),fit=fits[rule][1],
                    source_sha256=source_sha,
                    training='Original 33-state county-attributed V2 panel; recurrent event labels; coefficients fitted separately for each reentry rule',
                    covariates='Population, 8-week recent incidence, distance-gravity and population-distance connectivity; original paper hyperparameters',
                    allocation_training='Unknown-county cases are NOT imputed into estimation; same coefficient fit shared by allocation rows within each reentry rule',
                    threshold='Consecutive full case-free weeks before prediction; first-ever-unaffected counties always at risk',
                    neighborhood='Census county adjacency graph, graph radius <=2, includes own county',
                    probability='Mean over imputation draws of eligibility × next-week episode-event probability'),
                    indent=2),encoding='utf-8')
            results.extend(dict(commit_hash=commit,snapshot_timestamp=str(r.snapshot_timestamp),
                                refit_schedule=sched,reentry_rule=rule,scenario=prior,status='ok')
                           for rule in RULES)
    return i,results


def _load_prob(root,dirname,sched,rule,geo):
    d={}
    fips=geo.fips.astype(str).to_numpy()
    for prior in PRIORS:
        path=root/dirname/sched/rule/prior/'county_forecasts.csv'
        if not path.exists():raise FileNotFoundError(path)
        frame=pd.read_csv(path,dtype={'fips':'string'}).set_index('fips')
        p=frame.forecast_probability.reindex(fips).to_numpy(float)
        if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
            raise ValueError(f'Invalid forecast probabilities in {path}')
        d[prior]=p
    return d


def _score_all(root,timeline,geo,neighbors,membership,schedules,bootstrap,auc_bootstrap,seed,scopes,outcomes):
    """Wide per-county and per-snapshot exports for every timestamp and every 2D cell."""
    from datetime import timedelta
    out=root/'latent_county_sa_rolling_2d'
    dest=out/'timestamp_evaluation'
    dest.mkdir(exist_ok=True,parents=True)
    timeline=timeline.copy().sort_values(['_time','commit_hash'],kind='mergesort').reset_index(drop=True)
    times=timeline['_time']
    last=timeline.iloc[-1]
    lastcut=pd.Timestamp(last.last_completed_week_end).normalize()
    lastknown,_,_=base.split(base.load_snapshot(base.source_of(SimpleNamespace(**last.to_dict()),root),lastcut),geo,membership)
    lastW=len(pd.date_range(START,lastcut,freq='7D'))
    lookup={f:i for i,f in enumerate(geo.fips)}
    final_counts=_observed_weekly(lastknown,lookup,lastW,len(geo))
    fips=geo.fips.astype(str).to_numpy();states=geo.state.astype(str).to_numpy()
    names=geo.NAME.fillna(geo.fips).astype(str).to_numpy() if 'NAME' in geo else fips
    static=root/'final'/'ks_latest'
    if not static.exists():static=root/'ks_latest'
    train=pd.read_pickle(static/'c.pkl');train['fips']=base.fips(train.fips)
    panel=np.isin(fips,train.fips.astype(str).to_numpy())
    scope_masks={'original_33_state_panel':panel,'all_geographies_exploratory':np.ones(len(geo),dtype=bool)}
    if scopes=='panel':scope_masks={'original_33_state_panel':panel}
    elif scopes=='all':scope_masks={'all_geographies_exploratory':np.ones(len(geo),dtype=bool)}
    obs_types=['retrospective','snapshot'] if outcomes=='both' else [outcomes]
    cache={}
    def observed(idx,cutoff):
        key=(idx,str(cutoff))
        if key not in cache:
            rr=SimpleNamespace(**timeline.iloc[idx].to_dict())
            frame=base.load_snapshot(base.source_of(rr,root),cutoff)
            known,_,_=base.split(frame,geo,membership)
            W=len(pd.date_range(START,cutoff,freq='7D'))
            cache[key]=_observed_weekly(known,lookup,W,len(geo))
        return cache[key]
    rows=[];coverage=[];pairrows=[]
    representative={}
    outfile=dest/'county_predictions.csv.gz'
    eventsfile=dest/'episode_events.csv.gz'
    hmain=True;hevents=True
    with gzip.open(outfile,'wt',compresslevel=3,encoding='utf-8') as fd, \
         gzip.open(eventsfile,'wt',compresslevel=3,encoding='utf-8') as fe:
        for idx,row in timeline.iterrows():
            commit=str(row.commit_hash)
            issue=row['_time']
            cutoff=pd.Timestamp(row.last_completed_week_end).normalize()
            target=cutoff+pd.Timedelta(days=7)
            if issue>base._cutoff(target):
                coverage.append(dict(snapshot_index=idx+1,commit_hash=commit,status='published_after_target_week'))
                continue
            W=len(pd.date_range(START,cutoff,freq='7D'))
            historical=observed(idx,cutoff)
            risk={r:status for r,status in _forecast_eligibility(historical,neighbors).items()}
            old=(historical>0).any(axis=1)
            last_self=np.where(historical>0,np.arange(W)[None,:],-10**7).max(axis=1)
            eligible_count={r:int(x.sum()) for r,x in risk.items()}
            target_i=int((target-START).days//7)
            follow_idx=None
            valid=np.flatnonzero((times>issue)&(times<=base._cutoff(target))&
                                  (~timeline.commit_hash.astype(str).str.startswith('simulated_precommit_')))
            if len(valid):follow_idx=int(valid[-1])
            for sched,_ in schedules:
                forecasts={}
                for rule in RULES:
                    try:forecasts[rule]=_load_prob(out,base._outname(commit),sched,rule,geo)
                    except FileNotFoundError:pass
                coverage.append(dict(snapshot_index=idx+1,commit_hash=commit,
                                     snapshot_timestamp=str(row.snapshot_timestamp),
                                     refit_schedule=sched,status='ready' if len(forecasts)==len(RULES) else 'missing_forecasts',
                                     reentry_rules_loaded=len(forecasts),
                                     observed_episode_eligible_A=eligible_count['A_never'],
                                     observed_episode_eligible_B=eligible_count['B_local4'],
                                     observed_episode_eligible_C=eligible_count['C_local8'],
                                     observed_episode_eligible_D=eligible_count['D_neighborhood4_hops2']))
                for outcome in obs_types:
                    follow_ts=''
                    if outcome=='retrospective':
                        if target_i>=lastW:continue
                        y=final_counts[:,target_i]>0
                        follow_ts=str(last.snapshot_timestamp)
                    else:
                        if commit.startswith('simulated_precommit_') or follow_idx is None:continue
                        follow=observed(follow_idx,target)
                        # Later newly reported cases, INCLUDING repeat reports.
                        # A case in a previous reporting week but added later to
                        # the archive is counted at its first observable snapshot.
                        y=follow.sum(axis=1)>historical.sum(axis=1)
                        follow_ts=str(timeline.iloc[follow_idx].snapshot_timestamp)
                    for rule,pred in forecasts.items():
                        for scope,mask in scope_masks.items():
                            keep=risk[rule]&mask
                            nf=int(keep.sum())
                            if not nf:continue
                            yy=y[keep]
                            ids=fips[keep]
                            n10=int(np.ceil(nf*.10));n25=int(np.ceil(nf*.25))
                            probs={s:pred[s][keep] for s in PRIORS}
                            tie=np.random.default_rng(_seed(seed,commit,sched,rule,scope,outcome)).random(nf)
                            ranks={};top10={};top25={};hits={}
                            for s in PRIORS:
                                order=np.lexsort((tie,-probs[s]))
                                rk=np.empty(nf,dtype=int);rk[order]=np.arange(1,nf+1)
                                ranks[s]=rk
                                top10[s]=rk<=n10;top25[s]=rk<=n25
                                hits[s]=(int((yy&top10[s]).sum()),int((yy&top25[s]).sum()))
                            common=dict(snapshot_index=idx+1,total_timestamps=len(timeline),
                                commit_hash=commit,snapshot_timestamp=str(row.snapshot_timestamp),
                                last_completed_week_end=str(cutoff.date()),forecast_week_end=str(target.date()),
                                forecast_week_index=target_i,refit_schedule=sched,reentry_rule=rule,
                                outcome_definition=outcome,scope=scope,followup_timestamp=follow_ts,
                                full_week_forecast=issue<=base._cutoff(cutoff),
                                at_risk_counties=nf,observed_episode_events=int(yy.sum()),
                                observed_first_ever_events=int((yy&(~old[keep])).sum()),
                                observed_repeat_episode_events=int((yy&old[keep]).sum()))
                            for s in PRIORS:
                                rows.append(dict(**common,scenario=s,top10_selected=n10,top25_selected=n25,
                                    top10_captured=hits[s][0],top25_captured=hits[s][1],
                                    top10_capture=(hits[s][0]/yy.sum() if yy.any() else np.nan),
                                    top25_capture=(hits[s][1]/yy.sum() if yy.any() else np.nan),
                                    auc=base._auc(yy,probs[s]),expected_episode_events=float(probs[s].sum())))
                            for s,r in base.PAIRS:
                                pairrows.append(dict(**common,scenario=s,reference=r,
                                    top10_difference=(hits[s][0]-hits[r][0])/yy.sum() if yy.any() else np.nan,
                                    top25_difference=(hits[s][1]-hits[r][1])/yy.sum() if yy.any() else np.nan,
                                    auc_difference=base._auc(yy,probs[s])-base._auc(yy,probs[r])))
                            data=pd.DataFrame(dict(
                                **common,fips=ids,state=states[keep],county_name=names[keep],
                                observed_episode=yy.astype('int8'),
                                previous_case_before_origin=old[keep].astype('int8'),
                                event_type=np.where(yy,np.where(old[keep],'repeat_episode','first_ever'),'no_event'),
                                last_observed_case_week_index=np.where(old[keep],last_self[keep],np.nan),
                                **{f'forecast_probability_{s}':probs[s] for s in PRIORS},
                                **{f'rank_{s}':ranks[s] for s in PRIORS},
                                **{f'in_top10_{s}':top10[s].astype('int8') for s in PRIORS},
                                **{f'in_top25_{s}':top25[s].astype('int8') for s in PRIORS}))
                            data.to_csv(fd,index=False,header=hmain);hmain=False
                            events=data.loc[data.observed_episode.eq(1)]
                            if len(events):
                                events.to_csv(fe,index=False,header=hevents);hevents=False
                            key=(sched,rule,outcome,scope,target)
                            if (not commit.startswith('simulated_precommit_') and
                                (key not in representative or issue<representative[key]['issued'])):
                                representative[key]=dict(issued=issue,commit=commit,
                                    y=yy.astype(np.uint8),p=probs,captures=hits,
                                    events=int(yy.sum()),first_ever=int((yy&~old[keep]).sum()),
                                    repeat=int((yy&old[keep]).sum()),
                                    forecast_week_index=target_i,forecast_week_end=str(target.date()),
                                    nf=nf)
            if (idx+1)%20==0 or idx==len(timeline)-1:
                print(f'2D dashboard evaluation: {idx+1}/{len(timeline)} timestamps',flush=True)
    if hmain:
        pd.DataFrame(columns=['snapshot_timestamp','reentry_rule','fips','observed_episode']).to_csv(outfile,index=False,compression='gzip')
    if hevents:
        pd.DataFrame(columns=['snapshot_timestamp','reentry_rule','fips','observed_episode']).to_csv(eventsfile,index=False,compression='gzip')
    pd.DataFrame(rows).to_csv(dest/'point_performance.csv',index=False)
    pd.DataFrame(pairrows).to_csv(dest/'point_paired_allocation_differences.csv',index=False)
    pd.DataFrame(coverage).to_csv(dest/'timestamp_coverage.csv',index=False)
    summaries=[];diffs=[];selected=[]
    keys=sorted(set(k[:4] for k in representative))
    for group in keys:
        ww=sorted([v for k,v in representative.items() if k[:4]==group],
                  key=lambda v:v['forecast_week_index'])
        sched,rule,outcome,scope=group
        for w in ww:
            selected.append(dict(refit_schedule=sched,reentry_rule=rule,
                outcome_definition=outcome,scope=scope,
                forecast_week_end=w['forecast_week_end'],
                selected_snapshot_timestamp=str(w['issued']),
                selected_commit_hash=w['commit'],observed_events=w['events'],
                observed_first_ever=w['first_ever'],observed_repeats=w['repeat']))
        bt=base._capture_bootstrap(ww,bootstrap,_seed(seed,*group,'capture'))
        aucbt=base._auc_bootstrap(ww,auc_bootstrap,_seed(seed,*group,'auc'))
        events=sum(w['events'] for w in ww)
        all_y=np.concatenate([w['y'] for w in ww])
        totals={s:np.array([sum(w['captures'][s][k] for w in ww) for k in (0,1)]) for s in PRIORS}
        av={s:base._auc(all_y,np.concatenate([w['p'][s] for w in ww])) for s in PRIORS}
        captured={s:totals[s]/events if events else np.array([np.nan,np.nan]) for s in PRIORS}
        prefix=dict(refit_schedule=sched,reentry_rule=rule,outcome_definition=outcome,
                    scope=scope,distinct_target_weeks=len(ww),observed_episode_events=events,
                    observed_first_ever_events=sum(w['first_ever'] for w in ww),
                    observed_repeat_episodes=sum(w['repeat'] for w in ww),
                    confidence_interval_unit='calendar week')
        for i,s in enumerate(PRIORS):
            l10,h10=base._quantiles(bt[:,i,0]);l25,h25=base._quantiles(bt[:,i,1]);la,ha=base._quantiles(aucbt[:,i])
            summaries.append(dict(**prefix,scenario=s,top10_captured=int(totals[s][0]),
                top25_captured=int(totals[s][1]),top10_capture=captured[s][0],
                top10_ci_lower=l10,top10_ci_upper=h10,top25_capture=captured[s][1],
                top25_ci_lower=l25,top25_ci_upper=h25,pooled_auc=av[s],
                auc_ci_lower=la,auc_ci_upper=ha))
        for s,r in base.PAIRS:
            i=PRIORS.index(s);j=PRIORS.index(r)
            l10,h10=base._quantiles(bt[:,i,0]-bt[:,j,0]);l25,h25=base._quantiles(bt[:,i,1]-bt[:,j,1])
            la,ha=base._quantiles(aucbt[:,i]-aucbt[:,j])
            diffs.append(dict(**prefix,scenario=s,reference=r,
                top10_difference=captured[s][0]-captured[r][0],top10_ci_lower=l10,top10_ci_upper=h10,
                top25_difference=captured[s][1]-captured[r][1],top25_ci_lower=l25,top25_ci_upper=h25,
                pooled_auc_difference=av[s]-av[r],auc_ci_lower=la,auc_ci_upper=ha))
    pd.DataFrame(summaries).to_csv(dest/'aggregate_performance_and_95pct_CI.csv',index=False)
    pd.DataFrame(diffs).to_csv(dest/'aggregate_paired_allocation_differences_and_95pct_CI.csv',index=False)
    pd.DataFrame(selected).to_csv(dest/'representative_week_selection.csv',index=False)
    metadata=dict(n_timestamps=len(timeline),reentry_rules=list(RULES),allocation_priors=list(PRIORS),
        reentry_definition='At week start, never-case counties eligible; after own case, require full quiet weeks since last case (B,C), or no case in self and two-hop neighborhood for four full weeks (D). Re-entry lasts until own next case.',
        outcome='Case in eligible county during forecast week, first-ever or repeat episode. Not proven biological reintroduction.',
        predictor_structure='Main paper four-parameter DG-PCS V2, fixed original hyperparameters',
        conditional_allocation='Coefficients refit for each reentry column using observed reports only, shared across allocation rows. Missing-county cases imputed only for forecasting.',
        comparisons='Allocation rows use same observed case outcomes within a reentry rule. Reentry columns have DIFFERENT risk sets and event definitions; their capture fractions and AUCs are not paired on identical outcomes.',
        regional_rule='Census 2025 county adjacency includes cross-state links; two adjacency hops includes self and all reachable counties, graph neighborhood fixed ahead of time.',
        bootstrap='2,000 capture and 300 AUC draws by default, one representative non-simulated snapshot per distinct target Friday; all scorable snapshots preserved in detailed exports.',
        limitations=['Cannot certify true disease reintroduction; recurrent reporting episode only.',
            'Simulated early precommit snapshots are retrospective approximations, not real historical vintages.',
            'Missing-county locations are not known event ground truth.',
            'Four-week fit uses original anchored schedule after week 8; weekly fit uses all completed weeks.',
            'Reference A reuses original forecasts where compatible. No new logistic or hazard recalibration.',
            'PCS national extrapolation retains original panel-anchored denominator.',
            'Retrospective outcomes use final observed county records; snapshot outcomes require later real archive.',
            'County adjacency graph may reflect border changes after the historical study period.'])
    (dest/'evaluation_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f'DONE evaluation: {len(rows)} per-scenario points; {len(summaries)} aggregated results; {dest}',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(r'C:\Users\nj7786\Downloads\MeaslesUS'))
    ap.add_argument('--adjacency',type=Path,default=None)
    ap.add_argument('--draws',type=int,default=300)
    ap.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1))
    ap.add_argument('--seed',type=int,default=20261014)
    ap.add_argument('--overwrite',action='store_true')
    ap.add_argument('--cadences',choices=['both','weekly','four_week'],default='both')
    ap.add_argument('--no-reuse-original',action='store_true',
                    help='Refit absorbing A even when matching original run outputs exist')
    ap.add_argument('--evaluation-only',action='store_true')
    ap.add_argument('--no-evaluation',action='store_true')
    ap.add_argument('--eval-scopes',choices=['both','panel','all'],default='both')
    ap.add_argument('--eval-outcomes',choices=['both','retrospective','snapshot'],default='both')
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--auc-bootstrap',type=int,default=300)
    args,_=ap.parse_known_args()
    if args.workers<1 or args.draws<2 or args.bootstrap<2 or args.auc_bootstrap<2:
        raise ValueError('Require workers>=1, draws>=2, bootstrap>=2')
    root=args.root
    sys.path[:0]=[str(Path(__file__).resolve().parent),str(root/'code'),str(root)]
    out=root/'latent_county_sa_rolling_2d';out.mkdir(parents=True,exist_ok=True)
    adjacency=_ensure_adjacency(root,args.adjacency)
    timeline=pd.read_csv(root/'jhu_commit_replay_v2'/'all_timeline_summary.csv',dtype={'commit_hash':'string'})
    timeline['_time']=pd.to_datetime(timeline.snapshot_timestamp,format='mixed',utc=True)
    timeline=timeline.sort_values(['_time','commit_hash'],kind='mergesort').reset_index(drop=True)
    schedules=[('weekly',1),('four_week',4)]
    if args.cadences!='both':schedules=[x for x in schedules if x[0]==args.cadences]
    if not args.evaluation_only:
        names=[base._outname(h) for h in timeline.commit_hash]
        if len(set(names))!=len(names):raise ValueError('Nonunique snapshot output folder names')
        tasks=[(i+1,len(timeline),{k:v for k,v in row.items() if not k.startswith('_')})
               for i,row in timeline.iterrows()]
        rows=[];fails=[]
        if args.workers==1:
            _worker_setup(str(root),str(adjacency),args.draws,args.seed,args.overwrite,schedules,not args.no_reuse_original)
            for task in tasks:
                try:
                    i,result=_worker_one(task);rows+=result
                    print(f'Completed [{i}/{len(tasks)}]: {len(result)} model scenarios',flush=True)
                except Exception as ex:
                    fails.append(dict(snapshot_index=task[0],error=repr(ex)))
                    print(f'FAILED [{task[0]}/{len(tasks)}]: {ex}',flush=True)
        else:
            # IPython %run on Windows defines functions under __main__; workers
            # need an importable named-module function for spawn serialization.
            named=importlib.import_module(Path(__file__).stem)
            with ProcessPoolExecutor(max_workers=args.workers,initializer=named._worker_setup,
                      initargs=(str(root),str(adjacency),args.draws,args.seed,args.overwrite,
                                schedules,not args.no_reuse_original)) as pool:
                fut={pool.submit(named._worker_one,t):t[0] for t in tasks}
                for f in as_completed(fut):
                    try:
                        i,result=f.result();rows+=result
                        print(f'Completed [{i}/{len(tasks)}]: {len(result)} model scenarios',flush=True)
                    except Exception as ex:
                        fails.append(dict(snapshot_index=fut[f],error=repr(ex)))
                        print(f'FAILED [{fut[f]}/{len(tasks)}]: {ex}',flush=True)
        pd.DataFrame(rows).to_csv(out/'all_2d_scenario_summary.csv',index=False)
        pd.DataFrame(fails,columns=['snapshot_index','error']).to_csv(out/'failed_2d_fits.csv',index=False)
        if fails:raise RuntimeError(f'{len(fails)} snapshot(s) failed; see {out / "failed_2d_fits.csv"}')
    if not args.no_evaluation:
        geo=pd.read_pickle(root/'final'/'national.pkl').copy()
        geo['fips']=base.fips(geo.fips)
        geo=geo.drop_duplicates('fips').reset_index(drop=True)
        near=_neighbors_2hop(geo,adjacency)
        members=base.region_members(root,geo)
        _score_all(root,timeline,geo,near,members,schedules,
                   args.bootstrap,args.auc_bootstrap,args.seed,args.eval_scopes,args.eval_outcomes)


if __name__=='__main__':
    main()
