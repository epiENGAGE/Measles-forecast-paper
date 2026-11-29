#!/usr/bin/env python3
"""Reproduce the five-region measles forward evaluation proposed Nov 13, 2026.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Grouping is explicit; each included state appears ONCE. Do not change silently.
REGIONS = {
    'TX/NM/KS': ('TX', 'NM', 'KS'),
    'West': ('AZ', 'CA', 'CO', 'ID', 'MT', 'NV', 'WA', 'WY'),
    'South': ('AR', 'DE', 'FL', 'GA', 'KY', 'MS', 'NC', 'SC', 'WV'),
    'Midwest': ('IN', 'MI', 'MO', 'ND', 'OH', 'SD', 'WI'),
    'Northeast': ('CT', 'ME', 'NH', 'NY', 'PA', 'RI'),
}
FOCAL = ('TX', 'NM', 'KS')
ACS = ('noncitizen_share', 'poverty_lt150', 'no_high_school', 'age_under18',
       'no_medicaid', 'uninsured', 'below_poverty', 'bachelors', 'snap_households')
SVI = ('svi_theme_1', 'svi_theme_2', 'svi_theme_3', 'svi_theme_4')
TRAIN_FIRST = 8
HOLD_FIRST = 45
MANUSCRIPT_H = (1.5, 3.0, 0.5, 100.0)


def say(*items):
    print(*items, flush=True)


def args_parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-root', default=None,
                   help='MeaslesUS root. Default: parent of this script\'s code/ directory.')
    p.add_argument('--tag', default='ks_latest')
    p.add_argument('--output', default='regional_validation_2026',
                   help='Output directory name under the project root, or an absolute path.')
    p.add_argument('--bootstrap', type=int, default=2000, help='Whole-week capture CI replicates.')
    p.add_argument('--auc-bootstrap', type=int, default=300, help='Whole-week pooled AUC CI replicates.')
    p.add_argument('--multiplicity-bootstrap', type=int, default=20000,
                   help='Paired maxT ACS/SVI multiplicity-adjustment replicates (default 20000).')
    p.add_argument('--seed', type=int, default=20261113)
    p.add_argument('--acs-mode', choices=('full', 'core', 'skip'), default='full',
                   help='Full=13 single ACS/SVI predictors and all 3 combined models; '
                        'core=three combined models only; skip=no ACS/SVI fits.')
    p.add_argument('--require-acs', action='store_true',
                   help='Exit if all 13 standardized ACS/SVI covariates are not available.')
    p.add_argument('--build-acs-cache', action='store_true',
                   help='Create missing ACS standardized cache using existing code/Census API/SVI data.')
    p.add_argument('--no-geographic-transfer', action='store_true',
                   help='Omit supplementary rolling out-of-region coefficient fitting.')
    p.add_argument('--no-four-week', action='store_true',
                   help='Omit original four-week cadence benchmark and saved-result comparison.')
    a = p.parse_args(argv)
    if a.bootstrap < 10 or a.auc_bootstrap < 10 or a.multiplicity_bootstrap < 10:
        p.error('Bootstrap iteration counts must be >=10.')
    return a


def load_core(root: Path):
    script_dir = Path(__file__).resolve().parent
    possibilities = [script_dir, root / 'code']
    for d in possibilities:
        if (d / 'acs_dgpcs_forward_holdout.py').is_file():
            sys.path.insert(0, str(d))
            import acs_dgpcs_forward_holdout as core
            return core, d / 'acs_dgpcs_forward_holdout.py'
    raise FileNotFoundError('Required original code file not found: '
                            '<MeaslesUS>/code/acs_dgpcs_forward_holdout.py. '
                            'Put this script inside the EXISTING code/ folder.')


def validate_panel(c, cw, ends, F, root: Path, tag: str):
    states = set(c.state.astype(str))
    expected_states = {s for group in REGIONS.values() for s in group}
    repeated = [s for s in expected_states if sum(s in group for group in REGIONS.values()) != 1]
    if repeated:
        raise AssertionError(f'Region mapping contains duplicates: {repeated}')
    missing = sorted(states - expected_states)
    unused = sorted(expected_states - states)
    if missing:
        raise ValueError('The county panel has states NOT assigned to any proposed region: '
                         + ', '.join(missing) + '. Edit REGIONS intentionally if this panel differs.')
    if unused:
        warnings.warn('Regions include states absent from panel: ' + ', '.join(unused))
    if cw.shape[1] <= HOLD_FIRST:
        raise ValueError('Panel must include weeks 45 onward for the forward holdout.')
    expected = sum(bool(np.any(cw[i] > 0)) for i in range(len(c)))
    counted = int(F['y'].sum())
    if expected != counted:
        raise AssertionError(f'Mismatch in first reports: panel {expected}, model {counted}.')
    if len(c) != 2153 or len(states) != 33 or counted != 360 or cw.shape[1] != 92:
        warnings.warn(f'PANEL DIFFERS FROM PAPER: counties={len(c)} (paper 2153), '
                      f'states={len(states)} (33), weeks={cw.shape[1]} (92), '
                      f'events={counted} (360). Check correct ks_latest panel!')
    say(f'Panel: {len(c)} counties, {len(states)} states, {cw.shape[1]} weeks, '
        f'{counted} first-ever county reports; root={root}, tag={tag}.')
    return missing, unused


def build_acs_cache_if_requested(root, core):
    out = root / 'acs_dgpcs_audit'
    path = out / 'ACS_model_covariates_standardized.csv'
    if path.exists():
        return path
    say('Building missing standardized ACS/SVI file via existing Census/SVI code ...')
    acs = core.load_census_acs(2023, out)
    c, _, _, _ = core.load_panel(root, BUILD_TAG)
    acs, labels = core.add_svi(acs, c, root)
    core.standardize_features(acs, c, out)
    say('Created:', path)
    return path


def get_covariates(root: Path, c: pd.DataFrame, mode: str, require: bool):
    path = root / 'acs_dgpcs_audit' / 'ACS_model_covariates_standardized.csv'
    if mode == 'skip':
        if require:
            raise ValueError('--require-acs cannot be used with --acs-mode skip.')
        return None, [], 'ACS/SVI deliberately skipped (--acs-mode skip).'
    if not path.is_file():
        if require:
            raise FileNotFoundError(f'Missing required ACS/SVI covariates: {path}. '
                                    'Run original ACS audit or use --build-acs-cache.')
        msg = f'ACS/SVI analyses SKIPPED: {path} was not found.'
        warnings.warn(msg)
        return None, [], msg
    t = pd.read_csv(path, dtype={'fips': str})
    if 'fips' not in t.columns or t.fips.isna().any():
        raise ValueError('ACS file must contain nonmissing fips column.')
    t['fips'] = t.fips.astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(5)
    if t.fips.duplicated().any():
        raise ValueError('Duplicate county FIPS in ACS/SVI standardized cache.')
    present = [x for x in ACS + SVI if x + '_standardized' in t.columns]
    omitted = sorted(set(ACS + SVI) - set(present))
    if omitted and require:
        raise ValueError('Missing requested 13 ACS/SVI features: ' + ', '.join(omitted))
    if omitted:
        warnings.warn('Partial ACS/SVI cache; unavailable models will be skipped: '+', '.join(omitted))
    merged = c[['fips']].merge(t[['fips'] + [x+'_standardized' for x in present]],
                               on='fips', how='left', validate='one_to_one')
    X = merged[[x+'_standardized' for x in present]].to_numpy(float)
    if not np.isfinite(X).all():
        raise ValueError('Non-finite ACS/SVI values after county FIPS merge. '
                         'Regenerate the original standardized feature file. No silent imputation.')
    say('ACS/SVI cache loaded:', path, 'features:', len(present), '/ 13')
    return X, present, 'ACS/SVI from ' + str(path)


def specifications(present, mode):
    output = []
    if mode == 'full':
        output.extend((x, [x]) for x in ACS + SVI if x in present)
    for name, group in (('ACS_9', list(ACS)), ('SVI_4', list(SVI)), ('ACS_SVI_13', list(ACS+SVI))):
        if all(x in present for x in group):
            output.append((name, group))
        else:
            say('SKIPPING', name, '(not all predictors available)')
    return output


def rolling_fit(core, F, X, included, label, cadence=1, train_county=None,
                predict_county=None, ridge=0.5):
    """Strict past-only expanding-window coefficient fits.

    train_county and predict_county are bool masks at county level, or None.
    """
    t, ii, y, W = F['tt'], F['ii'], F['y'], int(F['W'])
    train_county = np.ones(int(F['n']), bool) if train_county is None else train_county
    predict_county = np.ones(int(F['n']), bool) if predict_county is None else predict_county
    pred = np.full(len(t), np.nan)
    origin = np.full(len(t), -1, dtype=np.int16)
    theta = None
    updates = []
    previous_ridge = core.RIDGE
    try:
        core.RIDGE = float(ridge)
        for w in range(TRAIN_FIRST, W, cadence):
            train = np.flatnonzero((t < w) & train_county[ii])
            test = np.flatnonzero((t >= w) & (t < min(W, w+cadence)) & predict_county[ii])
            if len(test) == 0:
                continue
            if len(train) == 0 or not np.any(y[train] > 0):
                say(f'  {label}: week {w}: no training first reports in training region; skipping block.')
                continue
            if np.max(t[train]) >= w or np.min(t[test]) < w:
                raise AssertionError('Future data entered the training window.')
            theta = core.fit_one(train, F, X, included, start=theta)
            if not np.all(np.isfinite(theta)):
                raise RuntimeError(f'{label}: invalid fitted coefficients at t={w}')
            vals = core.predict(theta, F, X, included, test)
            if not np.all(np.isfinite(vals)) or (vals < 0).any() or (vals > 1).any():
                raise RuntimeError(f'{label}: invalid predictions at t={w}')
            pred[test] = vals
            origin[test] = w
            rec = dict(model=label, cadence_weeks=cadence, origin_week=w,
                       training_rows=int(len(train)), training_events=int(y[train].sum()),
                       predicted_rows=int(len(test)))
            rec.update({f'theta_{k}': float(v) for k, v in enumerate(theta)})
            updates.append(rec)
            if w == TRAIN_FIRST or w % 12 == 0:
                say(f'  {label}: refit {w}, training events={rec["training_events"]}, predicted rows={len(test)}')
    finally:
        core.RIDGE = previous_ridge
    return pred, pd.DataFrame(updates), origin


def metric_table(F, p, group, lo, hi, tie):
    """Rank within the group's eligible counties separately at each week."""
    t, y = F['tt'], F['y']
    use = group[F['ii']] & (t >= lo) & (t <= hi) & np.isfinite(p)
    rows = []
    for week in range(lo, min(hi, F['W']-1)+1):
        idx = np.flatnonzero(use & (t == week))
        if not len(idx):
            continue
        ranks = np.lexsort((tie[idx], -p[idx]))
        yy = y[idx][ranks]
        n = len(idx)
        rows.append(dict(week=int(week), at_risk=int(n), events=int(yy.sum()),
                         hit10=int(yy[:max(1,math.ceil(.10*n))].sum()),
                         hit25=int(yy[:max(1,math.ceil(.25*n))].sum()),
                         expected=float(np.sum(p[idx]))))
    ws = pd.DataFrame(rows, columns=['week','at_risk','events','hit10','hit25','expected'])
    return ws, use


def week_boot_capture(ws, B, seed):
    if ws.empty or ws.events.sum() == 0:
        return {s: (np.nan,np.nan) for s in ('top10','top25')}
    rng = np.random.default_rng(seed)
    A = ws[['events','hit10','hit25']].to_numpy(float)
    values = {'top10': [], 'top25': []}
    for start in range(0,B,500):
        ix = rng.integers(0,len(A),size=(min(500,B-start),len(A)))
        z = A[ix].sum(axis=1)
        ok = z[:,0] > 0
        if ok.any():
            values['top10'].extend((100*z[ok,1]/z[ok,0]).tolist())
            values['top25'].extend((100*z[ok,2]/z[ok,0]).tolist())
    return {k:tuple(np.percentile(v,[2.5,97.5])) if len(v) else (np.nan,np.nan)
            for k,v in values.items()}


def auc_week_boot(F, p, mask, B, seed):
    """Exact pooled AUC evaluated on resampled full weeks, not mean weekly AUC."""
    t, y = F['tt'], F['y']
    valid = np.flatnonzero(mask)
    if not len(valid) or len(np.unique(y[valid])) < 2:
        return np.nan, np.nan
    weeks = np.unique(t[valid])
    bucket = [valid[t[valid] == w] for w in weeks]
    rng = np.random.default_rng(seed)
    sampled = []
    for _ in range(B):
        pick = rng.integers(0, len(weeks), len(weeks))
        ix = np.concatenate([bucket[q] for q in pick])
        if len(np.unique(y[ix])) == 2:
            sampled.append(roc_auc_score(y[ix],p[ix]))
    return tuple(np.percentile(sampled,[2.5,97.5])) if sampled else (np.nan,np.nan)


def score_rows(F,p,group,lo,hi,tie,region,model,scale,B,AB,seed,with_ci=True):
    ws,mask=metric_table(F,p,group,lo,hi,tie)
    n=int(ws.at_risk.sum()) if len(ws) else 0
    events=int(ws.events.sum()) if len(ws) else 0
    h10=int(ws.hit10.sum()) if len(ws) else 0
    h25=int(ws.hit25.sum()) if len(ws) else 0
    valid=int(mask.sum())
    ref_events=int(F['y'][group[F['ii']] & (F['tt']>=lo) & (F['tt']<=hi)].sum())
    auc=float(roc_auc_score(F['y'][mask],p[mask])) if events and n>events else np.nan
    if with_ci:
        ci=week_boot_capture(ws,B,seed)
        alo,ahi=auc_week_boot(F,p,mask,AB,seed+17)
    else:
        ci={'top10':(np.nan,np.nan),'top25':(np.nan,np.nan)}
        alo,ahi=np.nan,np.nan
    record=dict(region=region,model=model,scale=scale,window=f'{lo}-{hi}',
                weeks_scored=int(len(ws)),county_weeks=n,events=events,
                events_in_full_panel=ref_events,omitted_events_due_to_missing_predictions=ref_events-events,
                hit10=h10,hit25=h25,
                capture10=100*h10/events if events else np.nan,
                capture10_ci_low=ci['top10'][0],capture10_ci_high=ci['top10'][1],
                capture25=100*h25/events if events else np.nan,
                capture25_ci_low=ci['top25'][0],capture25_ci_high=ci['top25'][1],
                pooled_auc=auc,auc_ci_low=alo,auc_ci_high=ahi,
                predicted_events=float(ws.expected.sum()) if len(ws) else 0.0,
                predicted_to_observed=float(ws.expected.sum()/events) if events else np.nan)
    week_rows=ws.assign(region=region,model=model,scale=scale,window=f'{lo}-{hi}')
    return record, week_rows


def features_by_region(c,cw):
    n,W = cw.shape
    state=c.state.astype(str).to_numpy()
    pop=c.E_TOTPOP.to_numpy(float)
    first=np.full(n,-1,dtype=int)
    for idx in range(n):
        nonzero=np.flatnonzero(cw[idx]>0)
        if len(nonzero):
            first[idx]=nonzero[0]
    rows=[]
    for name,states in REGIONS.items():
        mask=np.isin(state,states)
        cp=pop[mask]
        fl=first[mask]
        event_times=fl[fl>=0]
        top=np.argsort(-cp,kind='stable')[:max(1,math.ceil(.10*len(cp)))]
        rows.append(dict(region=name,states=', '.join(states),counties=int(mask.sum()),
                         median_county_population=float(np.median(cp)) if len(cp) else np.nan,
                         mean_county_population=float(cp.mean()) if len(cp) else np.nan,
                         first_report_count_total=int((fl>=0).sum()),
                         pct_counties_ever_reported=100*(fl>=0).mean() if len(cp) else np.nan,
                         pct_first_reports_in_most_populous_10pct=100*(fl[top]>=0).sum()/len(event_times)
                              if len(event_times) else np.nan,
                         median_first_report_week=float(np.median(event_times)) if len(event_times) else np.nan,
                         events_weeks_8_91=int(((fl>=8)&(fl<=91)).sum()),
                         events_weeks_45_91=int(((fl>=45)&(fl<=91)).sum())))
    return pd.DataFrame(rows)


def draw_figure(results,features,window,outbase,tag):
    f=features.set_index('region')
    x_regions=results['region'].tolist()
    x=np.array([f.loc[name,'median_first_report_week'] for name in x_regions],float)
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12,4.75),gridspec_kw={'width_ratios':[1.25,1]})
    pal=plt.get_cmap('tab10')
    for i, (_,r) in enumerate(results.iterrows()):
        c=pal(i%10)
        for metric,delta,mark in (('capture10',-0.65,'o'),('capture25',0.65,'s')):
            val=r[metric]
            lo=r[f'{metric}_ci_low'];hi=r[f'{metric}_ci_high']
            if np.isfinite(val):
                error=np.array([[max(0,val-lo)],[max(0,hi-val)]]) if np.isfinite(lo+hi) else None
                ax1.errorbar(x[i]+delta,val,yerr=error,fmt=mark,color=c,capsize=3,markersize=6,
                             linewidth=1.4,label=('_nolegend_' if i else
                             ('Top 10%' if metric=='capture10' else 'Top 25%')))
        val=r['pooled_auc'];lo=r['auc_ci_low'];hi=r['auc_ci_high']
        if np.isfinite(val):
            error=np.array([[max(0,val-lo)],[max(0,hi-val)]]) if np.isfinite(lo+hi) else None
            ax2.errorbar(x[i],val,yerr=error,fmt='o',color=c,capsize=3,markersize=6,linewidth=1.4)
    for i, (_,r) in enumerate(results.iterrows()):
        if np.isfinite(r['pooled_auc']):
            ax2.annotate(x_regions[i], (x[i],r['pooled_auc']),
                         xytext=(4,-13), textcoords='offset points',fontsize=8,
                         color=pal(i%10))
    for ax in (ax1,ax2):
        ax.set_xticks([0,20,40,60,80,100])
        ax.set_xlim(-3, max(95,float(np.nanmax(x))+9))
        ax.grid(axis='y',alpha=0.2)
        ax.set_xlabel('Median week of county first reports',fontsize=10)
    ax1.axhline(10,color='gray',linestyle='--',linewidth=.8)
    ax1.axhline(25,color='gray',linestyle=':',linewidth=.8)
    ax2.axhline(.5,color='gray',linestyle='--',linewidth=.8)
    ax1.set_ylabel('First reports captured within region (%)')
    ax1.set_ylim(0,100)
    ax2.set_ylim(0,1)
    ax2.set_ylabel('Pooled AUC within region')
    ax1.set_title('A  |  Regional top-k capture')
    ax2.set_title('B  |  Regional discrimination')
    # Circle/square marker meanings are the same for all geographic-region colors.
    from matplotlib.lines import Line2D
    ax1.legend(handles=[Line2D([0],[0],marker='o',linestyle='none',color='black',label='Top 10%'),
                        Line2D([0],[0],marker='s',linestyle='none',color='black',label='Top 25%')],
               frameon=False,loc='upper right',fontsize=8)
    fig.suptitle(f'Regional one-week-ahead measles forecast: weeks {window.replace("-", "–")}',
                 fontsize=12,fontweight='bold')
    fig.text(.5,.005,'Weekly past-only coefficient refitting; rankings within each region. '
             '95% intervals: whole-week bootstrap. Weeks 8–44 overlap structural tuning.',
             ha='center',va='bottom',fontsize=8)
    fig.tight_layout(rect=[0,.055,1,.94])
    fig.savefig(str(outbase)+'.png',dpi=230,bbox_inches='tight')
    fig.savefig(str(outbase)+'.pdf',bbox_inches='tight')
    plt.close(fig)
    say('Figure:', outbase, '{png,pdf}')


def paired_familywise(weekly_data,B,seed):
    """Week-level paired contrast for all comparable ACS models, plus maxT intervals.

    Used only for national forward-holdout calibrated top-10 and top-25 capture.
    MaxT correction covers all model/threshold comparisons supplied.
    """
    baseline=weekly_data.get('Baseline')
    if baseline is None or baseline.empty:
        return pd.DataFrame()
    comparisons=[]
    for name,ws in weekly_data.items():
        if name=='Baseline' or ws.empty:
            continue
        if not np.array_equal(ws.week.to_numpy(),baseline.week.to_numpy()):
            continue
        if not np.array_equal(ws.events.to_numpy(),baseline.events.to_numpy()):
            continue
        comparisons.append((name, ws))
    if not comparisons:
        return pd.DataFrame()
    ev=baseline.events.to_numpy(float)
    den=ev.sum()
    if den==0:return pd.DataFrame()
    base=np.array([baseline.hit10.to_numpy(float),baseline.hit25.to_numpy(float)])
    diff=np.concatenate([np.stack([ws.hit10.to_numpy(float)-base[0],
                                  ws.hit25.to_numpy(float)-base[1]]) for _,ws in comparisons],axis=0)
    pt=100*diff.sum(1)/den
    rng=np.random.default_rng(seed)
    samples=[]
    for start in range(0,B,500):
        ix=rng.integers(0,len(ev),(min(500,B-start),len(ev)))
        ds=ev[ix].sum(1)
        numer=diff[:,ix].sum(axis=2).T
        val=np.divide(100*numer,ds[:,None],out=np.full_like(numer,np.nan),where=ds[:,None]>0)
        samples.append(val)
    sims=np.vstack(samples)
    valid=np.isfinite(sims).all(axis=1)
    sims=sims[valid]
    if not len(sims):return pd.DataFrame()
    max_margin=float(np.percentile(np.max(np.abs(sims-pt[None,:]),axis=1),95))
    ci=np.percentile(sims,[2.5,97.5],axis=0)
    rows=[]
    for k,(name,_) in enumerate(comparisons):
        for j,(threshold,index) in enumerate((('top10',2*k),('top25',2*k+1))):
            rows.append(dict(model=name,threshold=threshold,
                             difference_pp=float(pt[index]),ci_low=float(ci[0,index]),
                             ci_high=float(ci[1,index]),
                             simultaneous_low=float(pt[index]-max_margin),
                             simultaneous_high=float(pt[index]+max_margin),
                             bootstrap_valid=int(len(sims)),family_comparisons=diff.shape[0]))
    return pd.DataFrame(rows)


def saved_check(root,tag,F,ties,original_four_week_cal):
    path=root/tag/'results.pkl'
    if not path.exists():
        return {'status':'No results.pkl; legacy reproduction comparison unavailable.'}
    try:
        r=pd.read_pickle(path)
        n=len(F['tt'])
        if not (np.array_equal(np.asarray(r['tt'])[:n],F['tt']) and
                np.array_equal(np.asarray(r['ii'])[:n],F['ii']) and
                np.array_equal(np.asarray(r['y'])[:n],F['y'])):
            return {'status':'Saved results row IDs do NOT match current panel; comparison REFUSED.'}
        h,_=r['best']['V2']
        old=np.asarray(r['res']['pooled']['cal']['V2'])[:n]
        use=(F['tt']>=HOLD_FIRST)&np.isfinite(old)&np.isfinite(original_four_week_cal)
        ws,_=metric_table(F,old,np.ones(F['n'],bool),45,91,ties)
        ws2,_=metric_table(F,original_four_week_cal,np.ones(F['n'],bool),45,91,ties)
        return {'status':'Compared saved calibrated V2 results with recomputed four-week baseline',
                'saved_structural_hyperparameters':repr(h),
                'saved_capture10':float(ws.hit10.sum()/ws.events.sum()*100),
                'saved_capture25':float(ws.hit25.sum()/ws.events.sum()*100),
                'refit_capture10':float(ws2.hit10.sum()/ws2.events.sum()*100),
                'refit_capture25':float(ws2.hit25.sum()/ws2.events.sum()*100),
                'n_compared_rows':int(use.sum()),
                'prediction_max_abs_difference':float(np.max(np.abs(old[use]-original_four_week_cal[use])))
                if use.any() else None}
    except (KeyError,IndexError,TypeError,ValueError) as exc:
        return {'status':f'Could not align/read saved V2 predictions: {type(exc).__name__}: {exc}'}


def main(argv=None):
    global BUILD_TAG
    args=args_parse(argv)
    script_dir=Path(__file__).resolve().parent
    project_root=(Path(args.project_root).expanduser().resolve() if args.project_root else
                  (script_dir.parent if script_dir.name=='code' else Path.cwd().resolve()))
    BUILD_TAG=args.tag
    out=Path(args.output)
    if not out.is_absolute():out=project_root/out
    out=out.resolve()
    if out == project_root / args.tag or out==project_root/'code':
        raise ValueError('Output must not overwrite data panel or source code.')
    if out.exists() and any(out.iterdir()):
        # Reruns must not silently overwrite earlier generated outputs.
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        destination=out.with_name(out.name+'_'+stamp)
        if destination.exists():
            raise FileExistsError(f'Output already exists: {destination}. Pass a unique --output name.')
        say(f'Previous output directory is nonempty; writing NEW run to {destination}')
        out=destination
    out.mkdir(parents=True,exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    say('===== Geographic validation, independent run =====')
    say('Project root:',project_root)
    say('Output:',out)
    core,source_path=load_core(project_root)
    c,cw,D,ends=core.load_panel(project_root,args.tag)
    F=core.construct_rows(c,cw,D)
    # Match the original model.py's float32 cached exposure precision.
    F['S']=F['S'].astype(np.float32).astype(float)
    F['C']=F['C'].astype(np.float32).astype(float)
    validate_panel(c,cw,ends,F,project_root,args.tag)
    if tuple(float(x) for x in (core.GAMMA,core.TAU,core.POP_EXPONENT,core.RHO_KM)) != MANUSCRIPT_H:
        raise ValueError('Source acs_dgpcs_forward_holdout.py structural settings DIFFER from manuscript. '
                         'Do not run until fixed hyperparameters are verified.')
    if args.build_acs_cache and args.acs_mode!='skip':
        build_acs_cache_if_requested(project_root,core)
    X,keys,cov_note=get_covariates(project_root,c,args.acs_mode,args.require_acs)
    if X is None:X=np.zeros((len(c),0),dtype=float)
    xi={name:i for i,name in enumerate(keys)}
    ties=np.random.default_rng(1).random(len(F['tt']))
    groups={name:c.state.isin(states).to_numpy() for name,states in REGIONS.items()}
    all_counties=np.ones(len(c),bool)
    feat=features_by_region(c,cw)
    feat.to_csv(out/'regional_features.csv',index=False)
    pd.DataFrame([{'region':n,'state':s} for n,v in REGIONS.items() for s in v]).to_csv(
        out/'region_state_mapping.csv',index=False)
    pd.DataFrame({'week':np.arange(len(ends)),'week_ending':pd.to_datetime(ends)}).to_csv(
        out/'week_date_lookup.csv',index=False)
    say('Running main baseline: nationwide weekly coefficient refitting...')
    base_raw,base_par,base_origin=rolling_fit(core,F,X,[], 'Baseline',1)
    base_cal=core.historical_recalibrate(F,base_raw)
    params=[base_par]
    predictions={'Baseline':{'raw':base_raw,'cal':base_cal}}
    national=[]; weekly=[]; regional=[]
    for period in ((45,91),(8,91),(8,44)):
        lo,hi=period
        for scale,p in (('raw',base_raw),('cal',base_cal)):
            record,ws=score_rows(F,p,all_counties,lo,hi,ties,'National','Baseline',scale,
                                 args.bootstrap,args.auc_bootstrap,args.seed,with_ci=(lo!=8 or hi!=44))
            national.append(record);weekly.append(ws)
    for region,g in groups.items():
        for lo,hi in ((8,91),(45,91)):
            record,ws=score_rows(F,base_cal,g,lo,hi,ties,region,'Baseline','cal',
                                 args.bootstrap,args.auc_bootstrap,args.seed+sum(map(ord,region)))
            regional.append(record);weekly.append(ws)
    regional_df=pd.DataFrame(regional)
    regional_df.to_csv(out/'regional_forward_performance.csv',index=False,float_format='%.8g')
    regional_df.merge(feat,on='region',how='left',validate='many_to_one').to_csv(
        out/'regional_supplement_table.csv',index=False,float_format='%.8g')
    pd.concat(weekly,ignore_index=True).to_csv(out/'week_level_performance.csv',index=False,float_format='%.8g')
    for window in ('8-91','45-91'):
        chosen=regional_df[regional_df.window==window].copy()
        chosen=chosen.sort_values('region',key=lambda col:col.map(
            feat.set_index('region')['median_first_report_week'].to_dict()))
        draw_figure(chosen.reset_index(drop=True),feat,window,
                    out/'figures'/('regional_forward_weeks_'+window.replace('-','_')),args.tag)

    reference_note={'status':'Four-week benchmark omitted by option.'}
    if not args.no_four_week:
        say('Running 4-week refitting reference for original-method audit...')
        old_raw,old_par,old_origin=rolling_fit(core,F,X,[],'Baseline_4week',4)
        old_cal=core.historical_recalibrate(F,old_raw)
        predictions['Baseline_4week']={'raw':old_raw,'cal':old_cal}
        params.append(old_par)
        for scale,p in (('raw',old_raw),('cal',old_cal)):
            for lo,hi in ((45,91),(8,91)):
                record,_=score_rows(F,p,all_counties,lo,hi,ties,'National','Baseline_4week',scale,
                                    args.bootstrap,args.auc_bootstrap,args.seed,with_ci=True)
                national.append(record)
        reference_note=saved_check(project_root,args.tag,F,ties,old_cal)
        say('Saved baseline comparison:',reference_note['status'])

    # National ACS: all 13 individuals, ACS9, SVI4, joint13 when available.
    comparison_weeks={}
    baseline_ws,_=metric_table(F,base_cal,all_counties,45,91,ties)
    comparison_weeks['Baseline']=baseline_ws
    acs_specs=specifications(keys,args.acs_mode) if args.acs_mode!='skip' else []
    acs_results=[]
    for name,pred_names in acs_specs:
        idx=[xi[x] for x in pred_names]
        say(f'Running ACS/SVI exploratory nationwide model {name} ({len(idx)} predictors)...')
        raw,pcoef,_=rolling_fit(core,F,X,idx,name,1)
        cal=core.historical_recalibrate(F,raw)
        predictions[name]={'raw':raw,'cal':cal}
        params.append(pcoef)
        for scale,p in (('raw',raw),('cal',cal)):
            record,ws=score_rows(F,p,all_counties,45,91,ties,'National',name,scale,
                                 args.bootstrap,args.auc_bootstrap,args.seed,with_ci=False)
            acs_results.append(record)
            if scale=='cal':
                comparison_weeks[name]=ws
    if acs_results:
        pd.DataFrame(acs_results).to_csv(out/'acs_svi_national_extensions.csv',index=False,float_format='%.8g')
        comparisons=paired_familywise(comparison_weeks,args.multiplicity_bootstrap,args.seed+55)
        comparisons.to_csv(out/'acs_svi_paired_differences.csv',index=False,float_format='%.8g')
    else:
        say('No ACS/SVI models run: check ACS cache / options. Baseline+regional still completed.')

    # Supplementary geographic transfer: train in nonfocal only, forecast focal.
    transfer=[]
    if not args.no_geographic_transfer:
        say('Running supplementary rolling geographic transfer, train outside TX/NM/KS...')
        focal=groups['TX/NM/KS'];other=~focal
        trans_raw,trans_par,_=rolling_fit(core,F,X,[],'Transfer_Baseline',1,
                                         train_county=other,predict_county=focal)
        params.append(trans_par)
        for lo,hi in ((8,91),(45,91)):
            rec,_=score_rows(F,trans_raw,focal,lo,hi,ties,'TX/NM/KS','Transfer_Baseline','raw',
                             args.bootstrap,args.auc_bootstrap,args.seed+99)
            transfer.append(rec)
        if 'ACS_SVI_13' in predictions:
            X_nonfocal=X.copy()
            mu=X_nonfocal[other].mean(axis=0)
            sd=X_nonfocal[other].std(axis=0)
            X_nonfocal=(X_nonfocal-mu)/np.where(sd>1e-8,sd,1)
            trans_ext,trans_ext_par,_=rolling_fit(core,F,X_nonfocal,[xi[k] for k in ACS+SVI],
                                                  'Transfer_ACS_SVI_13',1,
                                                  train_county=other,predict_county=focal)
            params.append(trans_ext_par)
            for lo,hi in ((8,91),(45,91)):
                rec,_=score_rows(F,trans_ext,focal,lo,hi,ties,'TX/NM/KS','Transfer_ACS_SVI_13','raw',
                                 args.bootstrap,args.auc_bootstrap,args.seed+99)
                transfer.append(rec)
        pd.DataFrame(transfer).to_csv(out/'geographic_transfer_supplement.csv',index=False,float_format='%.8g')

    pd.DataFrame(national).to_csv(out/'national_forward_performance.csv',index=False,float_format='%.8g')
    pd.concat(params,ignore_index=True).to_csv(out/'parameter_updates.csv',index=False,float_format='%.10g')
    pd.DataFrame([reference_note]).to_csv(out/'four_week_reference_audit.csv',index=False)
    # Save row indices and raw/cal prediction arrays in a native, provenance-tagged archive.
    archive={'week':F['tt'],'county_index':F['ii'],'first_report':F['y'],
             'fips':c.fips.to_numpy(str),'state':c.state.to_numpy(str),
             'ties':ties,'predictions':predictions,
             'method':'Fixed DG--PCS, expanding-window weekly coefficients'}
    pd.to_pickle(archive,out/'all_predictions.pkl')


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('\nERROR:',type(exc).__name__,str(exc),file=sys.stderr)
        traceback.print_exc()
        print('\nCheck <MeaslesUS>/ks_latest/ for original panel data and '
              '<MeaslesUS>/code/acs_dgpcs_forward_holdout.py for original source.',file=sys.stderr)
        sys.exit(1)
