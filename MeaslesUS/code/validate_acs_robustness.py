#!/usr/bin/env python3
r"""Audit ACS/SVI model-selection claims without re-fitting models or downloading data.

Uses MeaslesUS/acs_dgpcs_audit/ACS_weekly_audit.csv and (when present)
MeaslesUS/ks_latest/results.pkl created by the original code/run.py.

Checks the source-panel agreement, reconstructs the original V2 rolling baseline,
compares that reference with the ACS script's baseline by prediction week,
computes week-paired, simultaneous 95% bootstrap intervals over ALL evaluated
models and both top-10/25 capture thresholds, and evaluates early/late holdout
stability. The exploratory bootstrap does NOT establish independent confirmation.

From Spyder (with this file under MeaslesUS/code):
    runfile(r'C:\Users\nj7786\Downloads\MeaslesUS\code\validate_acs_robustness.py',
            args='--project-root .',
            wdir=r'C:\Users\nj7786\Downloads\MeaslesUS')
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BASE = 'DG--PCS reference (no added ACS)'
TARGET = 'ALL ACS + SVI jointly'
MODEL_ORDER = ['ALL ACS variables jointly', 'ALL four SVI themes jointly', TARGET]


def saved_reference_weekly(results_path: Path, first: int = 45):
    """Reconstruct exact original manuscript reference V2 weekstats from results.pkl."""
    r = pd.read_pickle(results_path)  # Only load your own trusted project files.
    p = np.asarray(r['res']['pooled']['cal']['V2'], dtype=float)
    tt = np.asarray(r['tt'], dtype=int)
    lab = np.asarray(r['lab'], dtype=bool)
    y = np.asarray(r['y'], dtype=float)
    ii = np.asarray(r['ii'], dtype=int)
    if not all(len(a) == len(tt) for a in (p, lab, y, ii)):
        raise ValueError('results.pkl prediction and outcome arrays are not aligned.')
    rnd = np.asarray(r.get('rnd', np.random.default_rng(1).random(len(tt))), dtype=float)
    if len(rnd) != len(tt):
        raise ValueError('results.pkl tie-breaker vector length mismatch.')
    mask = lab & (tt >= first) & np.isfinite(p)
    rows = []
    for w in np.unique(tt[mask]):
        idx = np.flatnonzero(mask & (tt == w))
        order = np.lexsort((rnd[idx], -p[idx]))
        yy = y[idx][order]
        rows.append(dict(week=int(w), original_at_risk=len(idx), original_events=int(yy.sum()),
                         original_top10=int(yy[:max(1, int(np.ceil(.10 * len(idx))))].sum()),
                         original_top25=int(yy[:max(1, int(np.ceil(.25 * len(idx))))].sum())))
    return pd.DataFrame(rows)


def load_audit(path: Path):
    df = pd.read_csv(path)
    required = {'model', 'week', 'n_at_risk', 'n_events', 'top10_hits', 'top25_hits'}
    missing = required - set(df)
    if missing:
        raise ValueError(f'ACS_weekly_audit.csv is missing columns: {sorted(missing)}')
    if df.duplicated(['model', 'week']).any():
        raise ValueError('Repeated model/week rows in the ACS audit.')
    if BASE not in set(df.model) or TARGET not in set(df.model):
        raise ValueError('Missing the baseline or combined ACS+SVI model in audit CSV.')
    df = df[df.week >= 45].copy()
    models = list(df['model'].drop_duplicates())
    weeks = np.sort(df['week'].unique())
    if len(weeks) == 0:
        raise ValueError('No holdout rows in the ACS audit.')
    if not np.array_equal(weeks, np.arange(45, 92)):
        print('WARNING: week range is not all 47 weeks 45..91:', weeks.tolist())
    for name, d in df.groupby('model'):
        if not np.array_equal(np.sort(d.week.to_numpy()), weeks):
            raise ValueError(f'Different forecast weeks for {name}.')
    for col in ('n_at_risk', 'n_events'):
        n = df.pivot(index='week', columns='model', values=col).loc[weeks]
        if not (n.eq(n.iloc[:, 0], axis=0)).all().all():
            raise ValueError(f'Models have different {col}; cannot compare fairly.')
    for k in ('n_events', 'top10_hits', 'top25_hits'):
        if (df[k] < 0).any() or (df[k] > df.n_at_risk).any():
            raise ValueError(f'Invalid {k} values.')
    return df, models, weeks


def matrix_from_weekly(df, weeks, models, var):
    return df.pivot(index='week', columns='model', values=var).loc[weeks, models].to_numpy(dtype=int)


def bootstrap_intervals(events, base10, base25, matrix10, matrix25, B, seed):
    """Week-block paired, selection-aware *exploratory* simultaneous CIs."""
    n, m = matrix10.shape
    if len(events) != n or matrix25.shape != (n, m):
        raise ValueError('Bootstrap input dimensions inconsistent.')
    E = int(events.sum())
    if E == 0:
        raise ValueError('No first reports in held-out weeks.')
    obs10 = 100.0 * (matrix10.sum(0) - base10.sum()) / E
    obs25 = 100.0 * (matrix25.sum(0) - base25.sum()) / E
    rng = np.random.default_rng(seed)
    # Resample entire weeks and use same resampling for all models/thresholds.
    deltas = np.empty((B, 2 * m), dtype=float)
    for start in range(0, B, 1000):
        stop = min(start + 1000, B)
        idx = rng.integers(0, n, size=(stop-start, n))
        denom = events[idx].sum(1)
        denom = np.where(denom > 0, denom, np.nan)
        b10 = base10[idx].sum(1)
        b25 = base25[idx].sum(1)
        deltas[start:stop, :m] = 100 * (matrix10[idx].sum(1) - b10[:, None]) / denom[:, None]
        deltas[start:stop, m:] = 100 * (matrix25[idx].sum(1) - b25[:, None]) / denom[:, None]
    obs = np.concatenate([obs10, obs25])
    individual = np.nanpercentile(deltas, [2.5, 97.5], axis=0)
    # Correction includes selection among all m candidates AND either threshold.
    errors = deltas - obs
    maxabs = np.nanmax(np.abs(errors), axis=1)
    critical = float(np.nanpercentile(maxabs, 95))
    simultaneous_low = obs - critical
    simultaneous_high = obs + critical
    return obs, individual, simultaneous_low, simultaneous_high, critical


def split_stats(df, reference, models, ranges):
    out = []
    for label, wstart, wend in ranges:
        subset = df[(df.week >= wstart) & (df.week <= wend)]
        ev_perweek = subset[subset.model == BASE].set_index('week')['n_events']
        e = int(ev_perweek.sum())
        if e == 0:
            continue
        orig = None
        if reference is not None:
            orig = reference[(reference.week >= wstart) & (reference.week <= wend)]
        for model in models:
            mod = subset[subset.model == model]
            if orig is not None:
                b10 = int(orig.original_top10.sum())
                b25 = int(orig.original_top25.sum())
            else:
                base = subset[subset.model == BASE]
                b10 = int(base.top10_hits.sum())
                b25 = int(base.top25_hits.sum())
            h10, h25 = int(mod.top10_hits.sum()), int(mod.top25_hits.sum())
            out.append(dict(period=label, weeks=f'{wstart}-{wend}', model=model, first_reports=e,
                            baseline_top10_hits=b10, model_top10_hits=h10,
                            delta_top10_pp=100*(h10-b10)/e,
                            baseline_top25_hits=b25, model_top25_hits=h25,
                            delta_top25_pp=100*(h25-b25)/e))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--tag', default='ks_latest')
    ap.add_argument('--bootstraps', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    project = Path(args.project_root).resolve()
    source = project / 'acs_dgpcs_audit' / 'ACS_weekly_audit.csv'
    out = project / 'acs_dgpcs_audit' / 'robustness_checks'
    out.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(f'Cannot find {source}. Run the existing ACS script first.')
    df, models, weeks = load_audit(source)
    print(f'ACS audit loaded: {len(models)} specifications, {len(weeks)} holdout weeks.')
    base = df[df.model == BASE][['week', 'n_at_risk', 'n_events', 'top10_hits', 'top25_hits']].copy()
    reference_path = project / args.tag / 'results.pkl'
    orig = None
    if reference_path.exists():
        orig = saved_reference_weekly(reference_path)
        merged = base.merge(orig, on='week', how='outer', validate='one_to_one', indicator=True)
        merged['top10_hit_difference'] = merged['original_top10'] - merged['top10_hits']
        merged['top25_hit_difference'] = merged['original_top25'] - merged['top25_hits']
        merged.to_csv(out / 'Baseline_original_vs_ACS_by_week.csv', index=False)
        same = ((merged['_merge'] == 'both').all()
                and (merged['n_events'] == merged['original_events']).all()
                and (merged['n_at_risk'] == merged['original_at_risk']).all())
        print('\nORIGINAL SAVED BASELINE CHECK:')
        print('  Original V2:', int(orig.original_events.sum()), 'events;',
              int(orig.original_top10.sum()), 'top-10 hits;',
              int(orig.original_top25.sum()), 'top-25 hits')
        print('  ACS script V2:', int(base.n_events.sum()), 'events;',
              int(base.top10_hits.sum()), 'top-10 hits;',
              int(base.top25_hits.sum()), 'top-25 hits')
        print('  Same weekly risk sets and outcomes:', same)
        if not same:
            raise RuntimeError('Original vs ACS risk sets/outcomes differ. '
                               'STOP before comparing models; inspect Baseline_original_vs_ACS_by_week.csv.')
        discrep = merged[(merged.top10_hit_difference != 0) | (merged.top25_hit_difference != 0)]
        print('  Weeks with baseline ranking disagreement:', discrep.week.tolist())
        if len(discrep):
            print(discrep[['week', 'n_events', 'top10_hits', 'original_top10',
                           'top25_hits', 'original_top25']].to_string(index=False))
        orig = orig.sort_values('week')
    else:
        print(f'WARNING: {reference_path} not found. Using ACS-script baseline only.')
        print('Cannot claim reconciliation with the manuscript without original results.pkl.')

    # For scientific attribution use BOTH the ACS-code baseline and, if present,
    # the original reference forecasts. A model change in optimization code can
    # otherwise be mistaken for an effect of ACS covariates.
    ev = base.sort_values('week').n_events.to_numpy(int)
    mat10 = matrix_from_weekly(df, weeks, models, 'top10_hits')
    mat25 = matrix_from_weekly(df, weeks, models, 'top25_hits')
    lookup = {name: i for i, name in enumerate(models)}
    other_models = [x for x in models if x != BASE]
    idx = np.array([lookup[x] for x in other_models])
    base10_acs = mat10[:, lookup[BASE]]
    base25_acs = mat25[:, lookup[BASE]]
    baselines = [('ACS script baseline', base10_acs, base25_acs)]
    if orig is not None:
        baselines.append(('Original saved model V2',
                          orig.original_top10.to_numpy(int), orig.original_top25.to_numpy(int)))
    result_rows = []
    for name, b10, b25 in baselines:
        obs, indci, simlo, simhi, crit = bootstrap_intervals(
            ev, b10, b25, mat10[:, idx], mat25[:, idx], args.bootstraps, args.seed)
        m = len(other_models)
        for j, model in enumerate(other_models):
            for threshold, k in [('top10', j), ('top25', m+j)]:
                result_rows.append(dict(baseline=name, model=model, threshold=threshold,
                    delta_capture_pp=obs[k], ci95_individual_low=indci[0, k],
                    ci95_individual_high=indci[1, k],
                    ci95_simultaneous_low=simlo[k], ci95_simultaneous_high=simhi[k],
                    simultaneous_margin_pp=crit, comparisons_adjusted=2*m))
        print(f'\n{name}: exploratory 95% simultaneous familywise bootstrap')
        print(f'  Adjusted over {m} alternative models x 2 capture thresholds = {2*m} comparisons.')
        for feature in MODEL_ORDER:
            if feature in other_models:
                j = other_models.index(feature)
                print(f'  {feature}: top10 {obs[j]:+.2f} pp '
                      f'(unadjusted [{indci[0,j]:+.2f}, {indci[1,j]:+.2f}]; '
                      f'simultaneous [{simlo[j]:+.2f}, {simhi[j]:+.2f}])')
    pd.DataFrame(result_rows).to_csv(out / 'Selection_adjusted_capture_comparisons.csv', index=False)

    keep = [x for x in MODEL_ORDER if x in models]
    splits = [('earlier holdout', 45, 67), ('later holdout', 68, 91),
              ('first third', 45, 60), ('middle third', 61, 75), ('last third', 76, 91)]
    stability = []
    for label, _, _ in baselines:
        ref = orig if label == 'Original saved model V2' else None
        x = split_stats(df, ref, keep, splits)
        x.insert(0, 'baseline', label)
        stability.append(x)
    stability_df = pd.concat(stability, ignore_index=True)
    stability_df.to_csv(out / 'ACS_early_late_and_thirds_stability.csv', index=False)
    if len(stability_df):
        print('\nACS+SVI stability across time (post hoc, NOT independent validation):')
        x = stability_df[(stability_df.model == TARGET) &
                         stability_df.period.isin(['earlier holdout', 'later holdout'])]
        print(x[['baseline', 'period', 'first_reports', 'delta_top10_pp',
                 'delta_top25_pp']].to_string(index=False))
    # See which individual weeks contributed most to the combined model difference.
    ext = df[df.model == TARGET][['week', 'top10_hits', 'top25_hits']]
    week = base.merge(ext, on='week', suffixes=('_baseline', '_combined'), validate='one_to_one')
    if orig is not None:
        week = week.merge(orig[['week', 'original_top10','original_top25']],
                          on='week', validate='one_to_one')
        week['difference_top10_vs_original'] = week.top10_hits_combined - week.original_top10
        week['difference_top25_vs_original'] = week.top25_hits_combined - week.original_top25
    week['difference_top10_vs_ACS_baseline'] = week.top10_hits_combined - week.top10_hits_baseline
    week['difference_top25_vs_ACS_baseline'] = week.top25_hits_combined - week.top25_hits_baseline
    week.to_csv(out / 'ACS_plus_SVI_week_contributions.csv', index=False)
    print('\nSaved audits in:', out)
    print('This is post hoc/multiple-testing-aware sensitivity analysis, not independent confirmation.')
    print('For confirmation: lock a single model and evaluate truly new later snapshots/outbreaks, '
          'or use a prospectively prespecified external-geography holdout.')


if __name__ == '__main__':
    main()
