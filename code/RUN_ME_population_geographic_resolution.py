#!/usr/bin/env python3
"""Five-region week-44 model plus county population/geographic-resolution diagnostics.

Put THIS file, region_leave_one_out_full.py, and acs_dgpcs_forward_holdout.py
in <MeaslesUS>/code/. Then run this file in Spyder (F5), or:
    python code/regional_leave_one_out_REDUCED6.py --project-root .

Requires:
    ks_latest/{c.pkl,cw.npy,D.npy,ends.pkl}
    acs_dgpcs_audit/ACS_model_covariates_standardized.csv

Each region has FOUR forecasts, using identical eligible county/week outcomes:
    included baseline, included reduced6, held-out baseline, held-out reduced6.

Model structure (36 combinations) is retuned on weeks 0--44 within each
model/training-geography pair. National included models select structure using
all states; held-out models select it using the OTHER four regions only.
A separate ridge parameter for each reduced6 model is selected using a
train-<28/validation-28--44 split within its permitted training geography.
For a rigorous comparison, structural settings for each of the two models
are selected separately. For inclusion/exclusion arms, structural selection
uses the exact same permitted geography as weekly coefficient fitting.

For forecast week t (8--91), the fit uses only weeks <t from its allowed
training geography; forecasts are ranked WITHIN each evaluated region.
The 6 selected ACS/SVI covariates come from the original project cache; all fixed
pre-outbreak covariates, without contacting the Census API. Standardization
uses only the counties in the permitted fitting geography, never held-out
county distribution. Missing values in original cache are not re-imputed.

Original model hazard is (baseline DG+PCS hazard) * exp(X * beta), with
original intercept/gradient/bounds; the ridge penalty is passed explicitly
rather than relying on changes to a Python function's default argument.

Original baseline is REFITTED, never mixed with calibrated archives. All four
arms use RAW prediction probabilities. Previous case reports in evaluated
region ARE allowed in time-varying exposure construction, but none of its
outcomes enter coefficient fitting or development-period structure selection.

Outputs (never overwrite an existing nonempty output directory):
    regional_reduced6_leave_one_out_2026/
        regional_reduced6_four_arm_metrics.csv
        regional_reduced6_paired_differences.csv
        regional_reduced6_weekly_audit.csv
        regional_reduced6_selected_structures.csv
        regional_reduced6_development_ridge.csv
        regional_reduced6_weekly_coefficients.csv
        regional_reduced6_weeks_8_91.png
        regional_reduced6_weeks_45_91.png
        analysis_manifest.json

CAUTIONS:
- The weeks 8--44 descriptive evaluation overlaps structural tuning; only
  weeks 45--91 are temporally held out from structural/ridge selection.
- The six-variable subset was selected after inspecting correlations/PCA and
  prior model outcomes; this is EXPLORATORY, not independent confirmation.
- This is a CPU- and RAM-intensive 12 x 36-grid + weekly fit analysis.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score

# Bundle with region_leave_one_out_full.py; use its verified panel/exposure
# machinery and its original, published 36-configuration structural grid.
import region_leave_one_out_full as base

FEATURES = [
    'below_poverty',
    'no_high_school',
    'age_under18',
    'uninsured',
    'noncitizen_share',
    'svi_theme_4',
]
MODELS = ('baseline', 'reduced6')
GEOGRAPHIES = ('included', 'held_out')
WINDOWS = ((8, 91), (45, 91))
RIDGES = (0.5, 5.0, 25.0)


def cli():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-root', type=Path, default=None)
    p.add_argument('--tag', default='ks_latest')
    p.add_argument('--output', default='regional_reduced6_leave_one_out_2026')
    p.add_argument('--regions', nargs='+', choices=list(base.REGIONS), default=list(base.REGIONS))
    p.add_argument('--capture-bootstrap', type=int, default=1000)
    p.add_argument('--auc-bootstrap', type=int, default=200)
    p.add_argument('--seed', type=int, default=20261116)
    p.add_argument('--shared-structure', action='store_true',
                   help='Use baseline-selected structure for reduced6 in each geography (diagnostic only).')
    a = p.parse_args()
    if a.capture_bootstrap < 10 or a.auc_bootstrap < 10:
        p.error('bootstrap counts must be >= 10')
    return a


def load_fixed_covariates(root, c):
    path = root / 'acs_dgpcs_audit' / 'ACS_model_covariates_standardized.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing ACS/SVI covariate cache: {path}. Run the project ACS audit first.')
    df = pd.read_csv(path, dtype={'fips': str})
    wanted = [f'{x}_standardized' for x in FEATURES]
    missing = sorted(set(['fips'] + wanted) - set(df.columns))
    if missing:
        raise ValueError(f'Original ACS/SVI cache is missing columns: {missing}')
    df['fips'] = df['fips'].str.replace(r'\.0$', '', regex=True).str.zfill(5)
    if df.fips.duplicated().any():
        raise ValueError('Duplicate ACS/SVI FIPS values in original cache.')
    ref = c[['fips']].copy()
    ref['fips'] = ref['fips'].astype(str).str.zfill(5)
    merged = ref.merge(df[['fips'] + wanted], how='left', on='fips', validate='one_to_one')
    X = merged[wanted].to_numpy(float)
    if X.shape != (len(c), len(FEATURES)) or not np.isfinite(X).all():
        raise ValueError('ACS/SVI cache does not align with county panel, or contains missing/nonfinite values.')
    return X, str(path)


def standardize_train_geography(X0, allowed):
    """No held-out-region distribution enters covariate scaling."""
    mu = X0[allowed].mean(axis=0)
    sd = X0[allowed].std(axis=0)
    sd = np.where(sd >= 1e-8, sd, 1.0)
    Z = (X0 - mu) / sd
    if not np.isfinite(Z).all():
        raise ValueError('Non-finite ACS/SVI standardization.')
    return Z


def fit_with_ridge(core, idx, F, X, model, ridge, start=None):
    """Original fit_one minimization, explicitly pass the selected ridge.

    Important: setting core.RIDGE alone does NOT change the already bound
    default `ridge=RIDGE` in core.model_objective. This avoids that trap.
    """
    columns = [] if model == 'baseline' else list(range(X.shape[1]))
    cov = X[F['ii'][idx]][:, columns] if columns else np.zeros((len(idx), 0))
    bounds = [(-16, 0), (-16, 4), (-16, 4), (0, 2)] + [(-1.5, 1.5)] * len(columns)
    if start is None:
        x0 = np.asarray([-9.0, -5.0, -5.0, 0.6] + [0.0] * len(columns))
    else:
        x0 = np.asarray(start, float)
    res = minimize(core.model_objective, x0, method='L-BFGS-B', jac=True,
                   bounds=bounds,
                   args=(F['P'][idx], F['lnP'][idx], F['S'][idx], F['C'][idx], cov, F['y'][idx], ridge),
                   options={'maxiter': 200, 'ftol': 1e-9})
    if not np.all(np.isfinite(res.x)) or not np.isfinite(res.fun):
        raise RuntimeError(f'Nonfinite fit for {model}, ridge {ridge}.')
    if not res.success:
        base.log('  Optimizer note:', res.message)
    return res.x, float(res.fun)


def predict(core, theta, F, X, model, idx):
    cols = [] if model == 'baseline' else list(range(X.shape[1]))
    p = core.predict(theta, F, X, cols, idx)
    if not np.isfinite(p).all():
        raise RuntimeError('Nonfinite predicted hazards.')
    return p


def choose_ridge(core, F, X, allowed_counties, region, geo):
    in_geography = allowed_counties[F['ii']]
    tr = np.flatnonzero((F['tt'] < 28) & in_geography)
    va = np.flatnonzero((F['tt'] >= 28) & (F['tt'] <= 44) & in_geography)
    if F['y'][tr].sum() < 5 or F['y'][va].sum() < 3:
        raise RuntimeError(f'{region}/{geo}: insufficient outside-region pre-44 data '
                           'for development-only ridge selection.')
    scores = []
    for ridge in RIDGES:
        theta, loss = fit_with_ridge(core, tr, F, X, 'reduced6', ridge)
        pred = predict(core, theta, F, X, 'reduced6', va)
        score = float(log_loss(F['y'][va], np.clip(pred, 1e-12, 1 - 1e-9), labels=[0, 1]))
        scores.append(dict(region=region, geography=geo, ridge=ridge,
                           n_train=int(F['y'][tr].sum()), n_validation=int(F['y'][va].sum()),
                           validation_log_loss=score,
                           bound_coefficients=int((np.abs(theta[4:]) >= 1.499).sum())))
    winner = min(scores, key=lambda r: (r['validation_log_loss'], r['ridge']))['ridge']
    base.log(f'  {region}/{geo} ACS ridge selected: {winner}')
    return winner, scores


def structural_search(core, F, bank, allowed, X, region, geography, model, ridge, out):
    """Select this model's 36-grid using permitted counties in weeks 0--44 only."""
    training = np.flatnonzero((F['tt'] <= 44) & allowed[F['ii']])
    if not np.any(F['y'][training]):
        raise RuntimeError(f'No development events for {region}/{geography}.')
    scores = []
    best = None
    for j, settings in enumerate(base.GRID, 1):
        Ft = bank.attach(F, settings)
        theta, nll = fit_with_ridge(core, training, Ft, X, model, ridge)
        gamma, tau, a, rho = settings
        scores.append(dict(region=region, geography=geography, model=model,
                           grid_index=j, gamma=gamma, tau=tau, a=a, rho_km=rho,
                           penalized_nll=nll, train_events=int(F['y'][training].sum()),
                           ridge=ridge))
        if best is None or nll < best[0]:
            best = (nll, settings)
        if j % 12 == 0:
            base.log(f'  {region}/{geography}/{model}: {j}/36; best {best[1]}')
    pd.DataFrame(scores).to_csv(out / f'grid_{region.replace("/", "_")}_{geography}_{model}.csv', index=False)
    return tuple(best[1]), float(best[0])


def weekly_forecasts(core, F, X, allowed, target, region, geography, model, ridge):
    out = np.full(len(F['tt']), np.nan)
    records = []
    previous = None
    for week in range(8, 92):
        tr = np.flatnonzero((F['tt'] < week) & allowed[F['ii']])
        te = np.flatnonzero((F['tt'] == week) & target[F['ii']])
        if len(te) == 0:
            raise RuntimeError(f'No scored county-weeks for {region} in week {week}.')
        if F['y'][tr].sum() == 0:
            raise RuntimeError(f'{region}/{geography}/{model}: no training events at week {week}.')
        if geography == 'held_out' and np.any(target[F['ii'][tr]]):
            raise AssertionError('Target-region outcomes entered held-out fit.')
        theta, _ = fit_with_ridge(core, tr, F, X, model, ridge, start=previous)
        previous = theta
        out[te] = predict(core, theta, F, X, model, te)
        row = dict(region=region, geography=geography, model=model,
                   week=week, ridge=ridge, training_rows=len(tr),
                   training_first_reports=int(F['y'][tr].sum()),
                   target_eligible_counties=len(te))
        for i, value in enumerate(theta):
            row['theta_'+str(i) if i < 4 else FEATURES[i-4]] = float(value)
        records.append(row)
    return out, pd.DataFrame(records)


def weekly_scoring(F, probabilities, target, tie, region, geography, model, lo, hi):
    records = []
    for t in range(lo, hi + 1):
        idx = np.flatnonzero((F['tt'] == t) & target[F['ii']])
        if not len(idx) or not np.isfinite(probabilities[idx]).all():
            raise RuntimeError(f'Missing probabilities {region}/{geography}/{model} week {t}.')
        ranks = idx[np.lexsort((tie[idx], -probabilities[idx]))]
        yy = F['y'][ranks]
        n = len(ranks)
        records.append(dict(region=region, geography=geography, model=model, window=f'{lo}-{hi}',
                            week=t, eligible=n, events=int(yy.sum()),
                            hit10=int(yy[:max(1, math.ceil(0.10 * n))].sum()),
                            hit25=int(yy[:max(1, math.ceil(0.25 * n))].sum())))
    return pd.DataFrame(records)


def auc(F, p, target, lo, hi):
    idx = np.flatnonzero((F['tt'] >= lo) & (F['tt'] <= hi) & target[F['ii']])
    if len(np.unique(F['y'][idx])) < 2:
        return np.nan
    return float(roc_auc_score(F['y'][idx], p[idx]))


def paired_ci(F, p_a, p_b, ta, tb, target, lo, hi, capture_reps, auc_reps, seed):
    """Paired whole-week bootstrap for metrics and model B-minus-A differences."""
    if not ta.week.equals(tb.week) or not ta.events.equals(tb.events):
        raise ValueError('Paired outcomes or weeks differ.')
    rng = np.random.default_rng(seed)
    events = ta.events.to_numpy(int)
    n = len(ta)
    ids = rng.integers(0, n, size=(capture_reps, n))
    den = events[ids].sum(axis=1)
    result = {}
    for field in ('hit10', 'hit25'):
        h_a = ta[field].to_numpy(int)
        h_b = tb[field].to_numpy(int)
        for name, numer in (('a', h_a[ids].sum(1)), ('b', h_b[ids].sum(1)),
                            ('delta', (h_b-h_a)[ids].sum(1))):
            values = np.divide(100.0*numer, den,
                               out=np.full(capture_reps, np.nan), where=den>0)
            result[f'{name}_{field}'] = np.nanpercentile(values, [2.5, 97.5])
    idx = np.flatnonzero((F['tt'] >= lo) & (F['tt'] <= hi) & target[F['ii']])
    buckets = [idx[F['tt'][idx] == t] for t in range(lo, hi + 1)]
    aa, bb = [], []
    for _ in range(auc_reps):
        draw = rng.integers(0, n, size=n)
        sample = np.concatenate([buckets[int(j)] for j in draw])
        y = F['y'][sample]
        if np.unique(y).size != 2:
            continue
        aa.append(roc_auc_score(y, p_a[sample]))
        bb.append(roc_auc_score(y, p_b[sample]))
    if aa:
        result['a_auc'] = np.percentile(aa, [2.5, 97.5])
        result['b_auc'] = np.percentile(bb, [2.5, 97.5])
        result['delta_auc'] = np.percentile(np.asarray(bb)-np.asarray(aa), [2.5, 97.5])
    else:
        for col in ('a_auc', 'b_auc', 'delta_auc'):
            result[col] = [np.nan, np.nan]
    return result


def score_all(F, all_predictions, target, tie, region, capture_reps, auc_reps, seed):
    metrics, pairs, weekly_records = [], [], []
    for lo, hi in WINDOWS:
        tab = {}
        for geo, model in itertools.product(GEOGRAPHIES, MODELS):
            tab[geo,model] = weekly_scoring(F,all_predictions[geo,model],target,tie,
                                             region,geo,model,lo,hi)
            weekly_records.append(tab[geo,model])
        for geo, model in itertools.product(GEOGRAPHIES, MODELS):
            w = tab[geo,model]
            e = int(w.events.sum())
            if e == 0: raise RuntimeError(f'No evaluation events in {region}, {lo}-{hi}')
            p = all_predictions[geo,model]
            metrics.append(dict(region=region,window=f'{lo}-{hi}',geography=geo,model=model,
                                events=e,hit10=int(w.hit10.sum()),hit25=int(w.hit25.sum()),
                                capture10=100*w.hit10.sum()/e,capture25=100*w.hit25.sum()/e,
                                auc=auc(F,p,target,lo,hi)))
        comparisons = [
            ('reduced6_minus_baseline_included', ('included','baseline'), ('included','reduced6')),
            ('reduced6_minus_baseline_held_out', ('held_out','baseline'), ('held_out','reduced6')),
            ('held_minus_included_baseline', ('included','baseline'), ('held_out','baseline')),
            ('held_minus_included_reduced6', ('included','reduced6'), ('held_out','reduced6')),
        ]
        for label, arm_a, arm_b in comparisons:
            wa, wb = tab[arm_a], tab[arm_b]
            pa, pb = all_predictions[arm_a], all_predictions[arm_b]
            ci = paired_ci(F,pa,pb,wa,wb,target,lo,hi,capture_reps,auc_reps,
                           seed + sum(map(ord,region+label)) + lo)
            events = int(wa.events.sum())
            row = dict(region=region,window=f'{lo}-{hi}',contrast=label,events=events,
                       delta_capture10=100*(wb.hit10.sum()-wa.hit10.sum())/events,
                       delta_capture25=100*(wb.hit25.sum()-wa.hit25.sum())/events,
                       delta_auc=auc(F,pb,target,lo,hi)-auc(F,pa,target,lo,hi))
            for metric,key in (('capture10','hit10'),('capture25','hit25'),('auc','auc')):
                c = ci['delta_'+key]
                row[f'delta_{metric}_ci_low'] = float(c[0]); row[f'delta_{metric}_ci_high'] = float(c[1])
            pairs.append(row)
            # Record individual CIs as well; multiple comparisons can share a row.
            for arm, prefix in ((arm_a,'a'),(arm_b,'b')):
                row0 = next(x for x in metrics if x['region']==region and x['window']==f'{lo}-{hi}'
                            and (x['geography'],x['model'])==arm)
                for metric,key in (('capture10','hit10'),('capture25','hit25'),('auc','auc')):
                    if f'{metric}_ci_low' not in row0:
                        v=ci[f'{prefix}_{key}']
                        row0[f'{metric}_ci_low']=float(v[0]);row0[f'{metric}_ci_high']=float(v[1])
    return pd.DataFrame(metrics),pd.DataFrame(pairs),pd.concat(weekly_records,ignore_index=True)


def make_figures(metrics, window, out):
    df = metrics[metrics.window==window]
    order = [r for r in base.REGIONS if r in set(df.region)]
    fig, axs = plt.subplots(1,3,figsize=(14,4.1))
    specs=[('capture10','Top 10% capture (%)',10,100),('capture25','Top 25% capture (%)',25,100),
           ('auc','Pooled AUC',.5,1.0)]
    x=np.arange(len(order))
    for ax,(m,lab,chance,ylim) in zip(axs,specs):
        for region in order:
            d=df[df.region==region]
            color=base.REGION_COLORS[region]
            xx=order.index(region)
            for geo,model,shift,ls,marker in (
                ('included','baseline',-.16,'--','o'),
                ('included','reduced6',-.05,'--','s'),
                ('held_out','baseline',.06,'-','o'),
                ('held_out','reduced6',.17,'-','s'),
            ):
                rec=d[(d.geography==geo)&(d.model==model)].iloc[0]
                val=rec[m];low=rec[m+'_ci_low'];high=rec[m+'_ci_high']
                ax.errorbar(xx+shift,val,yerr=[[max(val-low,0)],[max(high-val,0)]],
                            fmt=marker,color=color,markersize=4.5,capsize=1.7,
                            markerfacecolor='white' if geo=='included' else color,
                            linewidth=1.0,elinewidth=.85)
        ax.axhline(chance,color='#99A2AD',linestyle=':',linewidth=1)
        ax.set_xticks(x);ax.set_xticklabels([r.replace('TX/NM/KS','TX/NM/KS') for r in order],
                                            rotation=25,ha='right',fontsize=8)
        ax.set_ylabel(lab)
        ax.grid(axis='y',alpha=.18)
        ax.set_ylim((0,ylim) if m!='auc' else (.45,1.0))
        ax.spines[['top','right']].set_visible(False)
    legend=[Line2D([0],[0],marker=m,color='#303946',linestyle='none',
                   markerfacecolor='white' if geo=='included' else '#303946',
                   label=f'{geo.replace("_"," ").title()} · {model}',markersize=6)
            for geo,model,m in (('included','baseline','o'),('included','Reduced 6','s'),
                                 ('held_out','baseline','o'),('held_out','Reduced 6','s'))]
    fig.legend(handles=legend,ncol=4,loc='lower center',frameon=False,fontsize=8,
               bbox_to_anchor=(.5,.015))
    fig.subplots_adjust(left=.055,right=.99,bottom=.29,top=.95,wspace=.24)
    path=out/f'regional_reduced6_weeks_{window.replace("-","_")}.png'
    fig.savefig(path,dpi=220,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
    base.log('Saved figure',path)


def main():
    args=cli()
    path=Path(__file__).resolve()
    root=(args.project_root or (path.parent.parent if path.parent.name=='code' else Path.cwd())).resolve()
    if str(root/'code') not in sys.path:sys.path.insert(0,str(root/'code'))
    out=Path(args.output)
    out=(out if out.is_absolute() else root/out).resolve()
    if out.exists() and any(out.iterdir()):
        out=out.with_name(out.name+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True,exist_ok=True)
    base.log('Project:',root)
    base.log('Output:',out)
    core=base.load_core(root)
    c,cw,D,ends,F=base.panel_and_baseline(root,args.tag,core)
    X0,covsource=load_fixed_covariates(root,c)
    bank=base.ExposureBank(c,cw,D)
    base.log('Computing original grid exposure matrices...')
    bank.warm_all()
    random_tie=np.random.default_rng(1).random(len(F['tt']))
    metrics=[]; contrasts=[]; weekly=[]; structures=[]; coefs=[]; ridge_rows=[]
    county_rows=[]

    # National included fits are the same for every region; do them once.
    national_mask=np.ones(len(c),dtype=bool)
    national_X=standardize_train_geography(X0,national_mask)
    national_ridge, rr=choose_ridge(core,F,national_X,national_mask,'ALL','included')
    ridge_rows.extend(rr)
    national_predict={}
    national_structure={}
    for model in MODELS:
        if model=='reduced6' and args.shared_structure:
            struct=national_structure['baseline']
            nll=np.nan
        else:
            struct,nll=structural_search(core,F,bank,national_mask,national_X,
                                         'ALL','included',model,
                                         national_ridge if model=='reduced6' else 0.5,out)
        national_structure[model]=struct
        structures.append(dict(region='ALL',geography='included',model=model,
                               gamma=struct[0],tau=struct[1],a=struct[2],rho_km=struct[3],
                               ridge=national_ridge if model=='reduced6' else 0.5,
                               penalized_nll=nll))
        p,coeff=weekly_forecasts(core,bank.attach(F,struct),national_X,national_mask,
                                 national_mask,'ALL','included',model,
                                 national_ridge if model=='reduced6' else 0.5)
        national_predict[model]=p
        coefs.append(coeff)

    for region in args.regions:
        base.log('\n===== Evaluating',region,'=====')
        target=c.state.isin(base.REGIONS[region]).to_numpy(bool)
        other=~target
        if int(target.sum()) == 0:
            raise ValueError('Region has no counties.')
        X=standardize_train_geography(X0,other)
        ridge,rr=choose_ridge(core,F,X,other,region,'held_out')
        ridge_rows.extend(rr)
        forecasts={('included',m):national_predict[m] for m in MODELS}
        local_struct={}
        for model in MODELS:
            if model=='reduced6' and args.shared_structure:
                struct=local_struct['baseline'];nll=np.nan
            else:
                struct,nll=structural_search(core,F,bank,other,X,region,'held_out',model,
                                             ridge if model=='reduced6' else 0.5,out)
            local_struct[model]=struct
            structures.append(dict(region=region,geography='held_out',model=model,
                                   gamma=struct[0],tau=struct[1],a=struct[2],rho_km=struct[3],
                                   ridge=ridge if model=='reduced6' else 0.5,
                                   penalized_nll=nll))
            p,coeff=weekly_forecasts(core,bank.attach(F,struct),X,other,target,
                                     region,'held_out',model,ridge if model=='reduced6' else 0.5)
            forecasts['held_out',model]=p
            coefs.append(coeff)
        # Save individual county-week risks and the EXACT original region-wide
        # weekly top-k selections, enabling population/geographic diagnostics.
        ii=np.flatnonzero(target[F['ii']] & (F['tt']>=8) & (F['tt']<=91))
        z=pd.DataFrame({
            'region':region,
            'state':c.state.to_numpy()[F['ii'][ii]],
            'fips':c.fips.astype(str).str.zfill(5).to_numpy()[F['ii'][ii]],
            'week':F['tt'][ii].astype(int),
            'population':c.E_TOTPOP.to_numpy(float)[F['ii'][ii]],
            'event':F['y'][ii].astype(int),
            'eligible':1,
        })
        z['eligible_region']=z.groupby('week')['week'].transform('size')
        for geo in GEOGRAPHIES:
            for model in MODELS:
                key=f'{geo}_{model}'
                probs=forecasts[geo,model][ii]
                z[key]=probs
                z[f'top10_{key}']=0
                z[f'top25_{key}']=0
                for week,loc in z.groupby('week',sort=False).indices.items():
                    loc=np.asarray(loc,dtype=int)
                    order=loc[np.lexsort((random_tie[ii[loc]],-probs[loc]))]
                    n=len(loc)
                    z.loc[order[:max(1,math.ceil(.10*n))],f'top10_{key}']=1
                    z.loc[order[:max(1,math.ceil(.25*n))],f'top25_{key}']=1
        # Check original model's ranking/capture implementation exactly.
        for geo in GEOGRAPHIES:
            for model in MODELS:
                col=f'{geo}_{model}'
                original=weekly_scoring(F,forecasts[geo,model],target,random_tie,
                                         region,geo,model,8,91)
                if int(z.loc[z.event.eq(1),f'top10_{col}'].sum())!=int(original.hit10.sum()):
                    raise AssertionError('County-level saved top10 differs from original scorer.')
                if int(z.loc[z.event.eq(1),f'top25_{col}'].sum())!=int(original.hit25.sum()):
                    raise AssertionError('County-level saved top25 differs from original scorer.')
        county_rows.append(z)
        # Persist completed regions before undertaking the next expensive fit.
        pd.concat(county_rows,ignore_index=True).to_csv(out/'county_week_predictions.csv',index=False)
        met,con,wk=score_all(F,forecasts,target,random_tie,region,
                             args.capture_bootstrap,args.auc_bootstrap,args.seed)
        metrics.append(met);contrasts.append(con);weekly.append(wk)
        # Save after every region so a later failure cannot erase completed work.
        pd.concat(metrics,ignore_index=True).to_csv(out/'regional_reduced6_four_arm_metrics.csv',index=False)
        pd.concat(contrasts,ignore_index=True).to_csv(out/'regional_reduced6_paired_differences.csv',index=False)
        pd.concat(weekly,ignore_index=True).to_csv(out/'regional_reduced6_weekly_audit.csv',index=False)
        pd.DataFrame(structures).to_csv(out/'regional_reduced6_selected_structures.csv',index=False)
        pd.DataFrame(ridge_rows).to_csv(out/'regional_reduced6_development_ridge.csv',index=False)
        pd.concat(coefs,ignore_index=True).to_csv(out/'regional_reduced6_weekly_coefficients.csv',index=False)
        base.log('Completed region:',region)

    result=pd.concat(metrics,ignore_index=True)
    for w in ('8-91','45-91'):
        make_figures(result,w,out)
    meta={
        'project_root':str(root), 'original_core':str(root/'code'/'acs_dgpcs_forward_holdout.py'),
        'covariates':covsource,'features':FEATURES, 'feature_count':len(FEATURES),
        'structural_grid':{'gamma':base.GAMMAS,'tau':base.TAUS,'a':base.POP_EXPS,'rho':base.RHOS},
        'structure_reselected_per_model':not args.shared_structure,
        'ridge_candidates':RIDGES,'ridge_training_weeks':'0-27','ridge_validation_weeks':'28-44',
        'structure_development_weeks':'0-44', 'weeks':['8-91','45-91'],
        'included_fit':'all states before forecast week',
        'held_out_fit':'all states outside evaluated region before forecast week',
        'held_out_exposure':'previous observations may include evaluated region',
        'scale':'uncalibrated forecast probabilities for every arm',
        'covariate_scaling':'within permitted training geography; no target-region covariate means/SD for held-out fits',
        'exploratory_warning':'Six-variable subset chosen after descriptive correlation/PCA and inspection of full-model regional outcomes; confirmatory performance claims require external validation',
        'date_utc':datetime.now(timezone.utc).isoformat(),
    }
    (out/'analysis_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    base.log('\nCOMPLETED. PRIMARY HOLDOUT RESULTS (45-91):')
    print(result[result.window=='45-91'][['region','geography','model','events','capture10','capture25','auc']].to_string(index=False))
    base.log('Wrote:',out)
    from geographic_resolution_report import run as geography_report
    geography_report(out/'county_week_predictions.csv',out/'geographic_resolution')


if __name__=='__main__':
    main()
