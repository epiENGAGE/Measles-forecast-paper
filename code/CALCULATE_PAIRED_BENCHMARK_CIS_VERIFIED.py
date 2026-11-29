# -*- coding: utf-8 -*-
"""Verified paired week-bootstrap confidence intervals for the manuscript.
"""
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(r'C:\Users\nj7786\Downloads\MeaslesUS')
N_BOOTSTRAP = 20000
RANDOM_SEED = 20261117
START_WEEK, END_WEEK = 45, 91

EXPECTED = {
    'Population-distance (DG+PCS)': (190, 99, 148),
    'Distance to recent cases': (190, 93, 128),
    'Distance-gravity': (190, 97, 131),
    'Population only': (190, 59, 102),
}
SCALES = {
    'Population-distance (DG+PCS)': 'cal',
    'Distance to recent cases': 'rank',
    'Distance-gravity': 'cal',
    'Population only': 'rank',
}


def locate_project():
    candidates = [PROJECT_ROOT, Path.cwd()]
    if '__file__' in globals():
        candidates.insert(0, Path(__file__).resolve().parent.parent)
    for c in candidates:
        if (c / 'ks_latest').is_dir():
            return c
    raise FileNotFoundError('Set PROJECT_ROOT to your MeaslesUS project directory.')


def locate_weekly_file(root):
    candidates = list(root.glob('figure2_seven_models_*/figure2_weekly_hits.csv'))
    candidates += list(root.glob('**/figure2_weekly_hits.csv'))
    candidates = sorted(set(p.resolve() for p in candidates if p.is_file()),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(
            'Missing figure2_weekly_hits.csv. Run the existing '
            'run_figure2_seven_models.py script, which generates '
            'all four benchmarks with identical seeded rankings. '
            'Do NOT use the older ks_latest/results.pkl cache.'
        )
    print('Benchmark source:', candidates[0])
    return candidates[0]


def pull_seven_model_weekly(df, name):
    required = {'model', 'scale', 'window', 'week', 'eligible', 'events', 'hit10', 'hit25'}
    if not required.issubset(df.columns):
        raise ValueError(f'Benchmark CSV missing columns: {required - set(df.columns)}')
    mask = (df['model'] == name) & (df['scale'] == SCALES[name]) & (df['window'].astype(str) == '45-91')
    out = df.loc[mask, ['week', 'eligible', 'events', 'hit10', 'hit25']].copy().sort_values('week')
    if len(out) != 47 or not np.array_equal(out.week.to_numpy(dtype=int), np.arange(45, 92)):
        raise ValueError(f'{name}: expected exactly one entry for every week 45 through 91; got {len(out)}')
    for k in ('week', 'eligible', 'events', 'hit10', 'hit25'):
        out[k] = pd.to_numeric(out[k], errors='raise').astype(int)
    exp = EXPECTED[name]
    got = (int(out.events.sum()), int(out.hit10.sum()), int(out.hit25.sum()))
    print(f'{name:32s} events / top10 / top25: {got}')
    if got != exp:
        raise ValueError(f'STOP: {name}: expected {exp}, found {got}. This is not the matching benchmark run.')
    return out.reset_index(drop=True)


def crosscheck_unified(root, ref):
    paths = sorted(root.glob('unified_16_models_*/sixteen_model_weekly_hits.csv'),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not paths:
        print('16-model weekly source not found; verified original seven-model baseline is used.')
        return
    p = paths[0]
    df = pd.read_csv(p)
    mask = (df.model == 'DG+PCS') & (df.scale == 'cal') & (df.week.between(45, 91))
    d = df.loc[mask, ['week', 'events', 'hit10', 'hit25']].sort_values('week').reset_index(drop=True)
    if len(d) != 47:
        print('16-model output has incomplete baseline; skipping cross-check:', p)
        return
    d = d.astype(int)
    totals = (int(d.events.sum()), int(d.hit10.sum()), int(d.hit25.sum()))
    print('16-model baseline audit:', totals, '| source:', p)
    if totals != EXPECTED['Population-distance (DG+PCS)']:
        raise ValueError('16-model audit does not match published baseline; investigate before reporting CIs.')
    for col in ('week', 'events'):
        if not np.array_equal(ref[col].to_numpy(), d[col].to_numpy()):
            raise ValueError(f'16-model baseline {col} is inconsistent with seven-model comparison.')
    for col in ('hit10', 'hit25'):
        discrepant = ref.loc[ref[col].to_numpy() != d[col].to_numpy(), 'week'].to_list()
        if discrepant:
            print(f'NOTE: same cumulative {col} count but week-level hits differ in weeks {discrepant}.')
            print('CI still uses the internally matched original seven-model comparison for all models.')
    print('16-model baseline totals and weekly event denominators verified.')


def paired_ci(a, b, col, week_samples):
    events = a.events.to_numpy(dtype=int)
    delta = a[col].to_numpy(dtype=int) - b[col].to_numpy(dtype=int)
    den = events[week_samples].sum(axis=1)
    draws = 100.0 * delta[week_samples].sum(axis=1) / np.maximum(den, 1)
    if not np.all(den > 0):
        raise ValueError('A bootstrap replicate sampled no events.')
    point = 100.0 * delta.sum() / events.sum()
    low, high = np.percentile(draws, [2.5, 97.5])
    return point, float(low), float(high)


def main():
    root = locate_project()
    source = locate_weekly_file(root)
    df = pd.read_csv(source)
    models = {name: pull_seven_model_weekly(df, name) for name in EXPECTED}
    ref = models['Population-distance (DG+PCS)']
    for name, other in models.items():
        for field in ('week', 'eligible', 'events'):
            if not np.array_equal(ref[field].to_numpy(), other[field].to_numpy()):
                raise ValueError(f'STOP: {name} does not share {field} with reference model.')
    print('\nAll four models share exactly the same 47 evaluation weeks, risks and outcomes.')
    crosscheck_unified(root, ref)
    rng = np.random.default_rng(RANDOM_SEED)
    samples = rng.integers(0, 47, size=(N_BOOTSTRAP, 47))
    rows = []
    print('\nPAIRED DIFFERENCES: DG+PCS MINUS BENCHMARK; 95% WEEK-BOOTSTRAP CI')
    for key, label in [('hit25', 'Top 25%'), ('hit10', 'Top 10%')]:
        for name in ('Distance to recent cases', 'Distance-gravity', 'Population only'):
            other = models[name]
            point, lo, hi = paired_ci(ref, other, key, samples)
            extra = int(ref[key].sum()-other[key].sum())
            print(f'{label:8s} vs {name:26s}: +{extra:2d} reports, '
                  f'{point:+.2f} pp (95% paired CI: {lo:+.2f} to {hi:+.2f} pp)')
            rows.append({'metric': label, 'comparison': f'DG+PCS minus {name}',
                         'events': int(ref.events.sum()),
                         'dgpcs_hits': int(ref[key].sum()), 'benchmark_hits': int(other[key].sum()),
                         'additional_first_reports': extra,
                         'difference_pp': point, 'paired_95ci_low_pp': lo,
                         'paired_95ci_high_pp': hi, 'bootstrap_replicates': N_BOOTSTRAP,
                         'source_weekly_file': str(source)})
    destination = root/'ks_latest'/'paired_benchmark_CIs_verified_45_91.csv'
    pd.DataFrame(rows).to_csv(destination, index=False)
    print('\nSAVED:', destination)
    print('For the two manuscript [XX] values, use Top 25% comparisons with')
    print('Distance to recent cases and Distance-gravity.')


if __name__ == '__main__':
    main()
