"""Spyder-ready, no-refit county surveillance budget experiment.
"""
from pathlib import Path
from datetime import datetime
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path(r'C:\Users\nj7786\Downloads\MeaslesUS')
SMALL_CUTOFF = 100_000
BUDGETS = (0.10, 0.25)
RESERVE_SHARES = (0.10, 0.20, 0.30, 0.40, 0.50)
WINDOWS = ((8, 91), (45, 91))
REGIONS = ('TX/NM/KS', 'West', 'South', 'Midwest', 'Northeast')
STRATA_EDGES = (-np.inf, 10_000, 50_000, 100_000, np.inf)
STRATA_NAMES = ('<10k', '10-50k', '50-100k', '>=100k')


def project_root():
    starts = ([Path(__file__).resolve().parent] if '__file__' in globals() else []) + [Path.cwd(), PROJECT]
    for start in starts:
        for candidate in (start, *start.parents):
            if (candidate / 'code' / 'RUN_ME_population_geographic_resolution.py').exists():
                return candidate
    if PROJECT.exists():
        return PROJECT
    raise FileNotFoundError('Cannot locate MeaslesUS. Edit PROJECT at the top of this script.')


def input_predictions(root):
    matches = sorted(root.glob('regional_reduced6_leave_one_out_2026*/county_week_predictions.csv'),
                     key=lambda p: p.stat().st_mtime, reverse=True)
    for path in matches:
        cols = set(pd.read_csv(path, nrows=0).columns)
        necessary = {'region', 'fips', 'week', 'population', 'event', 'eligible',
                     'held_out_baseline', 'included_baseline', 'top10_held_out_baseline',
                     'top25_held_out_baseline'}
        if necessary.issubset(cols):
            return path
    raise FileNotFoundError('No complete county_week_predictions.csv under '+str(root))


def ordered_indices(prob, keys):
    # Reproducible fixed FIPS tie-breaking for alternate priority policies.
    return np.lexsort((keys, -prob))


def proportional_slots(group_sizes, total):
    """Largest-remainder apportionment with exact budget and no overfilling."""
    n = sum(group_sizes)
    if n == 0: return [0] * len(group_sizes)
    exact = np.asarray(group_sizes, dtype=float) * total / n
    slots = np.floor(exact).astype(int)
    remaining = total - int(slots.sum())
    # Largest fractions first; deterministic tie by stratum index.
    priority = np.lexsort((np.arange(len(slots)), -(exact - slots)))
    for i in priority[:remaining]: slots[i] += 1
    assert sum(slots) == total and all(s <= n for s, n in zip(slots, group_sizes))
    return slots.tolist()


def choose(g, probability_col, budget, policy, reserve=0.):
    n = len(g)
    k = max(1, math.ceil(n * budget))
    pop = g['population'].to_numpy(float)
    scores = g[probability_col].to_numpy(float)
    keys = g['fips'].astype(str).to_numpy()
    all_order = ordered_indices(scores, keys)
    if policy == 'original':
        chosen = all_order[:k]
    elif policy == 'reserved':
        small_idx = np.flatnonzero(pop < SMALL_CUTOFF)
        n_reserved = min(k, len(small_idx), math.ceil(reserve * k))
        small_order = small_idx[ordered_indices(scores[small_idx], keys[small_idx])]
        first = small_order[:n_reserved]
        rest = all_order[~np.isin(all_order, first)][:k-n_reserved]
        chosen = np.concatenate([first, rest])
    elif policy == 'stratified':
        bands = np.digitize(pop, [10_000, 50_000, 100_000], right=False)
        indices = [np.flatnonzero(bands == i) for i in range(4)]
        slots = proportional_slots([len(idx) for idx in indices], k)
        chosen = np.concatenate([
            idx[ordered_indices(scores[idx], keys[idx])][:slot]
            for idx, slot in zip(indices, slots) if slot
        ])
    else:
        raise ValueError(policy)
    if len(chosen) != k or len(np.unique(chosen)) != k:
        raise AssertionError('Policy did not select exactly the available weekly budget.')
    out = np.zeros(n, dtype=bool)
    out[chosen] = True
    return out


def summarize(g):
    selected = g['selected'].astype(bool)
    event = g['event'].astype(bool)
    small = g['population'] < SMALL_CUTOFF
    es, el = int((event & small).sum()), int((event & ~small).sum())
    hs, hl = int((event & small & selected).sum()), int((event & ~small & selected).sum())
    all_events = es + el
    return dict(events=all_events, hits=hs+hl,
                capture=100*(hs+hl)/all_events if all_events else np.nan,
                small_events=es, small_hits=hs,
                small_capture=100*hs/es if es else np.nan,
                large_events=el, large_hits=hl,
                large_capture=100*hl/el if el else np.nan,
                selected_county_weeks=int(selected.sum()),
                selected_small_county_weeks=int((selected & small).sum()),
                selected_large_county_weeks=int((selected & ~small).sum()))


def main():
    root = project_root()
    source = input_predictions(root)
    d = pd.read_csv(source, dtype={'fips': str})
    d['week'] = pd.to_numeric(d.week, errors='raise').astype(int)
    required = ['region', 'fips', 'week', 'population', 'event', 'eligible',
                'held_out_baseline', 'included_baseline',
                'top10_held_out_baseline', 'top25_held_out_baseline']
    if d[required].isna().any().any():
        raise ValueError('Missing values in required prediction columns')
    if d.duplicated(['fips','week']).any():
        raise ValueError('Duplicate county-week predictions')
    if not set(d['event'].unique()).issubset({0,1}):
        raise ValueError('Events must be binary')
    if not d['eligible'].eq(1).all():
        raise ValueError('Input must contain only eligible county-weeks')
    if (d.population <= 0).any():
        raise ValueError('Non-positive population')
    if not np.isfinite(d[['held_out_baseline','included_baseline']].to_numpy(float)).all():
        raise ValueError('Nonfinite predicted risks')
    if set(d.region.unique()) != set(REGIONS):
        raise ValueError('Unexpected region set in county_week_predictions.csv')

    out = root / ('population_budget_allocation_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print('SOURCE:', source)
    print('OUTPUT:', out)

    # Two distinct operational decisions: within-region budgets using held-out
    # predictions, and a nationwide budget with nationally included predictions.
    # Do not pool held-out regional predictions to imply one national fit.
    records = []
    strategies = [('original', 0.)] + [('reserved', s) for s in RESERVE_SHARES] + [('stratified', 0.)]
    for scope, probability_col in [('regional_held_out', 'held_out_baseline'),
                                   ('national_included', 'included_baseline')]:
        groups = ['region','week'] if scope == 'regional_held_out' else ['week']
        for group_key, g in d.groupby(groups, sort=True):
            region = group_key[0] if scope == 'regional_held_out' else 'National'
            week = group_key[-1]
            for budget in BUDGETS:
                for policy, reserve in strategies:
                    selected = choose(g, probability_col, budget, policy, reserve)
                    if scope == 'regional_held_out' and policy == 'original':
                        # Preserve the source model's exact random-tie resolution.
                        col = f'top{int(budget*100)}_held_out_baseline'
                        selected = g[col].to_numpy(dtype=bool)
                        expected_budget = max(1, math.ceil(len(g)*budget))
                        if int(selected.sum()) != expected_budget:
                            raise AssertionError(f'Unexpected original ranking budget: {region}, week {week}')
                    group = g[['population', 'event']].copy()
                    group['selected'] = selected
                    records.append(dict(scope=scope, region=region, week=int(week),
                                        budget=budget, policy=policy, reserve=reserve,
                                        candidates=len(g), selected_count=int(selected.sum()),
                                        **summarize(group)))

    weekly = pd.DataFrame(records)
    weekly.to_csv(out / 'weekly_budget_results.csv', index=False)
    rows = []
    for lo, hi in WINDOWS:
        chunk = weekly[weekly.week.between(lo, hi)]
        for key, g in chunk.groupby(['scope','region','budget','policy','reserve'], dropna=False):
            counts = g[['events','hits','small_events','small_hits','large_events','large_hits',
                        'selected_county_weeks','selected_small_county_weeks',
                        'selected_large_county_weeks']].sum()
            e, se, le = int(counts.events), int(counts.small_events), int(counts.large_events)
            rows.append(dict(window=f'{lo}-{hi}',scope=key[0],region=key[1],
                             budget=key[2],policy=key[3],reserve=key[4],
                             weeks=int(g.week.nunique()), **counts.to_dict(),
                             overall_capture=100*counts.hits/e if e else np.nan,
                             small_capture=100*counts.small_hits/se if se else np.nan,
                             large_capture=100*counts.large_hits/le if le else np.nan))
    result = pd.DataFrame(rows)
    result.to_csv(out / 'budget_tradeoff_summary.csv', index=False)

    baseline = result[result.policy.eq('original')][['window','scope','region','budget','hits','small_hits','large_hits','overall_capture','small_capture']]
    baseline = baseline.rename(columns={k:'original_'+k for k in
                                        ['hits','small_hits','large_hits','overall_capture','small_capture']})
    result = result.merge(baseline,on=['window','scope','region','budget'],validate='many_to_one')
    for metric in ['hits','small_hits','large_hits','overall_capture','small_capture']:
        result['delta_'+metric] = result[metric] - result['original_'+metric]
    result.to_csv(out/'budget_tradeoff_with_differences.csv',index=False)

    for scope in ['regional_held_out', 'national_included']:
        for window in ['8-91','45-91']:
            for budget in BUDGETS:
                sub = result[(result.scope==scope)&(result.window==window)&(result.budget==budget)]
                fig, ax = plt.subplots(figsize=(7.6,5.5))
                for region, s in sub.groupby('region', sort=False):
                    ax.plot(s['overall_capture'],s['small_capture'],'o',alpha=.8,label=region)
                    for _, r in s.iterrows():
                        label = ('Original' if r.policy=='original' else
                                 ('Stratified' if r.policy=='stratified' else f'{r.reserve:.0%} reserve'))
                        ax.annotate(label,(r.overall_capture,r.small_capture),fontsize=7,xytext=(3,3),textcoords='offset points')
                ax.set_xlabel('All first reports captured (%)')
                ax.set_ylabel('First reports in counties <100k captured (%)')
                ax.set_title(f'{scope.replace("_", " ")} | weeks {window} | {int(budget*100)}% weekly budget')
                ax.grid(alpha=.2)
                if len(sub.region.unique())>1: ax.legend(frameon=False,fontsize=8)
                fig.tight_layout()
                fig.savefig(out/f'tradeoff_{scope}_{window}_{int(budget*100)}pct.png',dpi=200)
                plt.close(fig)

    print('\nREGIONAL HELD-OUT: WEEKS 45-91, 10% BUDGET')
    disp = result[(result.scope=='regional_held_out')&(result.window=='45-91')&(result.budget==.10)]
    print(disp[['region','policy','reserve','events','small_events','hits','small_hits',
                'overall_capture','small_capture','delta_hits','delta_small_hits']].to_string(index=False,float_format=lambda v:f'{v:.1f}'))
    print('\nNATIONAL INCLUDED: WEEKS 45-91, 10% BUDGET')
    disp = result[(result.scope=='national_included')&(result.window=='45-91')&(result.budget==.10)]
    print(disp[['policy','reserve','events','small_events','hits','small_hits',
                'overall_capture','small_capture','delta_hits','delta_small_hits']].to_string(index=False,float_format=lambda v:f'{v:.1f}'))
    print('\nSaved outputs:',out)
    print('NOTE: national_included is re-ranked from this experiment\'s included-baseline forecasts;')
    print('it is not assumed to reproduce the published national calibrated baseline.')

if __name__ == '__main__':
    main()
