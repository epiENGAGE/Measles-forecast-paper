# -*- coding: utf-8 -*-
"""Paired week-bootstrap: best top-25 extended model versus DG+PCS.
"""
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(r'C:\Users\nj7786\Downloads\MeaslesUS')
N_BOOTSTRAP = 20000
SEED = 20261117
BASELINE = 'DG+PCS'
EXTENDED = 'DG+PCS + ACS/SVI + MMR'
EXPECTED = {BASELINE: (190, 99, 148), EXTENDED: (190, 101, 153)}


def main():
    root = PROJECT_ROOT
    if not root.is_dir():
        root = Path(__file__).resolve().parent.parent
    folders = sorted(root.glob('unified_16_models_*/sixteen_model_weekly_hits.csv'),
                     key=lambda p: p.stat().st_mtime, reverse=True)
    if not folders:
        raise FileNotFoundError('Cannot find unified_16_models_*/sixteen_model_weekly_hits.csv under ' + str(root))
    source = folders[0]
    df = pd.read_csv(source)
    required = {'model', 'scale', 'week', 'eligible', 'events', 'hit10', 'hit25'}
    if not required.issubset(df.columns):
        raise ValueError('Weekly file missing columns: ' + str(required - set(df.columns)))
    subsets = {}
    for name in (BASELINE, EXTENDED):
        d = df.loc[(df['model'] == name) & (df['scale'] == 'cal') & df['week'].between(45, 91),
                   ['week', 'eligible', 'events', 'hit10', 'hit25']].sort_values('week').reset_index(drop=True)
        if not np.array_equal(d.week.to_numpy(), np.arange(45, 92)):
            raise ValueError('Missing/duplicated evaluation weeks for ' + name)
        d = d.astype(int)
        counts = (int(d.events.sum()), int(d.hit10.sum()), int(d.hit25.sum()))
        if counts != EXPECTED[name]:
            raise ValueError(f'STOP: {name} counts {counts} do not match expected {EXPECTED[name]}')
        subsets[name] = d
        print(f'{name}: events/top10/top25 = {counts}')
    a, b = subsets[EXTENDED], subsets[BASELINE]
    for col in ('week', 'eligible', 'events'):
        if not np.array_equal(a[col].to_numpy(), b[col].to_numpy()):
            raise ValueError('STOP: mismatch in paired evaluation ' + col)
    print('Verified: same 47 weeks, eligible risk sets, and first-report counts.')
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, 47, size=(N_BOOTSTRAP, 47))
    denominators = b.events.to_numpy()[samples].sum(axis=1)
    if np.any(denominators == 0):
        raise ValueError('Bootstrap sample without events')
    rows = []
    print('\nPAIRED DIFFERENCES: extended model MINUS DG+PCS')
    for column, label in (('hit10', 'Top 10%'), ('hit25', 'Top 25%')):
        diff_week = a[column].to_numpy() - b[column].to_numpy()
        draws = 100 * diff_week[samples].sum(axis=1) / denominators
        low, high = np.percentile(draws, (2.5, 97.5))
        difference = 100 * diff_week.sum() / b.events.sum()
        extra = int(diff_week.sum())
        print(f'{label}: +{extra} reports; {difference:+.2f} percentage points '
              f'(95% paired week-bootstrap CI: {low:+.2f} to {high:+.2f} pp)')
        rows.append({'metric': label, 'extended_model': EXTENDED, 'baseline': BASELINE,
                     'n_events': int(b.events.sum()), 'extended_hits': int(a[column].sum()),
                     'baseline_hits': int(b[column].sum()), 'additional_reports': extra,
                     'paired_difference_pp': difference, 'paired_95ci_low_pp': low,
                     'paired_95ci_high_pp': high, 'n_bootstrap': N_BOOTSTRAP,
                     'source_weekly_file': str(source)})
    dest = source.parent / 'best_extended_vs_baseline_paired_CIs.csv'
    pd.DataFrame(rows).to_csv(dest, index=False)
    print('\nSAVED:', dest)
    prior = source.parent / 'sixteen_model_paired_capture_differences.csv'
    if prior.exists():
        print('Original 16-model run also saved paired CIs:', prior)


if __name__ == '__main__':
    main()
