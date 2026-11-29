# -*- coding: utf-8 -*-
"""Create manuscript Table 2 from ORIGINAL SAVED outputs; no model fitting.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(r'C:\Users\nj7786\Downloads\MeaslesUS')
N_BOOTSTRAP = 20_000
SEED = 20261118
EVAL_WEEKS = np.arange(45, 92)


def get_root():
    opts = [PROJECT_ROOT]
    if '__file__' in globals():
        opts += [Path(__file__).resolve().parent.parent]
    opts += [Path.cwd(), Path.cwd().parent]
    for x in opts:
        if (x / 'ks_latest').is_dir():
            return x
    raise FileNotFoundError('Set PROJECT_ROOT at the top to your MeaslesUS folder.')


def locate(root, filename, preferred=()):
    for x in preferred:
        p = root / x / filename
        if p.is_file():
            return p
    matches = list(root.glob('**/' + filename))
    if not matches:
        raise FileNotFoundError('Required saved output not found: ' + filename)
    # Prefer original stable output paths; newer files can contain incompatible results.
    if len(matches) > 1:
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        print('Multiple copies of', filename, '; choosing newest:', matches[0])
    return matches[0]


def validate_counts(frame, label, weeks, expected):
    if len(frame) != len(weeks) or not np.array_equal(frame['week'].to_numpy(), np.array(weeks)):
        raise ValueError(f'{label}: wrong weekly index; expected exactly {len(weeks)} distinct weeks.')
    if frame[['events', 'hit10', 'hit25']].isna().any().any():
        raise ValueError(f'{label}: missing weekly first-report counts.')
    if ((frame.hit10 > frame.hit25) | (frame.hit25 > frame.events)).any():
        raise ValueError(f'{label}: inconsistent weekly capture counts.')
    actual = tuple(int(frame[c].sum()) for c in ('events', 'hit10', 'hit25'))
    print(f'{label:45s}: {actual} [events, hits10, hits25]')
    if actual != expected:
        raise ValueError(f'STOP: {label}: expected {expected}, got {actual}. Source mismatch.')


def make_ci(frame, seed):
    e = frame.events.to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(e), size=(N_BOOTSTRAP, len(e)))
    denom = e[ix].sum(axis=1)
    valid = denom > 0
    if valid.mean() < .99:
        raise ValueError('Too many bootstrap replicates with zero events.')
    vals = {}
    for metric in ['hit10', 'hit25']:
        hits = frame[metric].to_numpy(dtype=np.int64)
        point = 100.0 * hits.sum() / e.sum()
        draws = 100.0 * hits[ix[valid]].sum(axis=1) / denom[valid]
        low, high = np.percentile(draws, [2.5, 97.5])
        vals[metric] = (int(hits.sum()), float(point), float(low), float(high))
    return vals


def selected_national(root):
    p = locate(root, 'figure2_weekly_hits.csv')
    w = pd.read_csv(p)
    rows = w.loc[w.model.eq('Population-distance (DG+PCS)') &
                 w.scale.eq('cal') & pd.to_numeric(w.week).between(45, 91)].copy()
    if 'window' in rows.columns:
        rows = rows.loc[rows.window.astype(str).eq('45-91')]
    rows = rows.groupby('week', as_index=False)[['events', 'hit10', 'hit25']].sum().sort_values('week')
    rows['week'] = rows['week'].astype(int)
    validate_counts(rows, 'Primary national test', EVAL_WEEKS, (190, 99, 148))
    # The nationally calibrated AUC is stored in the model-comparison summary.
    summary = pd.read_csv(p.with_name('figure2_seven_model_results.csv'))
    auc_row = summary.loc[summary.model.eq('Population-distance (DG+PCS)') &
                          summary.scale.eq('cal') & summary.window.astype(str).eq('45-91')]
    if len(auc_row) != 1:
        raise ValueError('National AUC not uniquely present in original saved summary.')
    auc = float(auc_row.iloc[0]['auc'])
    if not np.isclose(auc, .832315, atol=.0005):
        raise ValueError(f'National calibrated AUC unexpected: {auc:.6f}')
    return rows, auc, p


def selected_geographic(root):
    p = locate(root, 'eight_model_weekly_hits.csv')
    w = pd.read_csv(p)
    w = w.loc[w.model.eq('DG+PCS') & w.window.astype(str).eq('45-91')].copy()
    out = {}
    for arm, expected in [('included', (190, 68, 105)), ('held_out', (190, 66, 108))]:
        part = w.loc[w.geography.eq(arm)]
        if set(part.region.unique()) != {'TX/NM/KS', 'West', 'South', 'Midwest', 'Northeast'}:
            raise ValueError(f'{arm}: missing one of the 5 geographic regions.')
        if len(part) != 5 * len(EVAL_WEEKS):
            raise ValueError(f'{arm}: expected 5 region rows per forecast week.')
        rows = part.groupby('week', as_index=False)[['events', 'hit10', 'hit25']].sum().sort_values('week')
        validate_counts(rows, 'Geographic validation - ' + arm, EVAL_WEEKS, expected)
        out[arm] = [rows, None]
    # MUST score individual county-week rows; an average of regional AUCs is invalid.
    q = locate(root, 'eight_model_county_week_predictions.csv')
    d = pd.read_csv(q, usecols=['model', 'week', 'event', 'included_raw', 'held_out_raw'])
    d = d.loc[d.model.eq('DG+PCS') & d.week.between(45, 91)]
    if len(d) != 89936 or int(d.event.sum()) != 190:
        raise ValueError('STOP: geographic county-week AUC source is not the matched 89,936/190 panel.')
    for arm, col in [('included', 'included_raw'), ('held_out', 'held_out_raw')]:
        if d[col].isna().any():
            raise ValueError(f'Nonfinite/missing {col} prediction values.')
        out[arm][1] = float(roc_auc_score(d.event, d[col]))
    return out, p, q


def selected_replay(root):
    base = root / 'latent_county_sa_rolling' / 'timestamp_evaluation'
    p = base / 'point_performance.csv'
    if not p.is_file():
        raise FileNotFoundError('Missing '+str(p)+'. Original timestamp replay results are required.')
    df = pd.read_csv(p, dtype={'commit_hash': 'string'})
    required = {'refit_schedule', 'outcome_definition', 'scope', 'scenario',
                'observation_status', 'full_week_forecast', 'simulated_precommit',
                'snapshot_timestamp', 'forecast_week_end', 'commit_hash',
                'first_case_events', 'top10_captured', 'top25_captured'}
    if not required.issubset(df):
        raise ValueError('Replay performance file lacks: '+str(required - set(df)))
    truth = lambda col: df[col].astype(str).str.lower().isin(['true', '1'])
    rows = df.loc[df.refit_schedule.eq('four_week') &
                  df.outcome_definition.eq('snapshot') &
                  df.scope.eq('original_33_state_panel') &
                  df.scenario.eq('uniform') &
                  df.observation_status.eq('scored') &
                  truth('full_week_forecast') & ~truth('simulated_precommit')].copy()
    rows['target'] = pd.to_datetime(rows.forecast_week_end).dt.normalize()
    # The manuscript replay ends with the forecast TARGET week ending
    # October 9, 2026. Do not accidentally include later archived forecasts:
    # the previous version imposed only the lower cutoff and counted 34.
    first_target = pd.Timestamp('2025-11-14')  # study week 45
    last_target = pd.Timestamp('2026-10-09')   # last replay target in manuscript
    outside = rows.loc[~rows.target.between(first_target, last_target)]
    if not outside.empty:
        print('Replay target weeks excluded outside manuscript window:',
              sorted(outside.target.dt.strftime('%Y-%m-%d').unique().tolist()))
    rows = rows.loc[rows.target.between(first_target, last_target)].copy()
    rows['issue'] = pd.to_datetime(rows.snapshot_timestamp, format='mixed', utc=True)
    rows = rows.sort_values(['target', 'issue', 'commit_hash']).drop_duplicates('target', keep='first')
    rows = rows.sort_values('target').reset_index(drop=True)
    if len(rows) != 31:
        print('Eligible replay target dates after the correct upper and lower cutoffs:')
        print(rows[['target', 'snapshot_timestamp', 'first_case_events',
                    'top10_captured', 'top25_captured']].to_string(index=False))
        raise ValueError(
            f'STOP: expected 31 full-week post-development replay forecasts '
            f'between {first_target.date()} and {last_target.date()}, '
            f'got {len(rows)}. No table was generated.'
        )
    keep = rows[['target', 'snapshot_timestamp', 'commit_hash']].copy()
    hits = rows[['first_case_events', 'top10_captured', 'top25_captured']].rename(
        columns={'first_case_events': 'events', 'top10_captured': 'hit10', 'top25_captured': 'hit25'})
    hits = hits.apply(pd.to_numeric, errors='raise').astype(int)
    hits.insert(0, 'week', np.arange(len(hits)))
    validate_counts(hits, 'Historical surveillance replay', np.arange(31), (143, 79, 112))
    # Compute pooled AUC over EXACTLY the matched county predictions.
    q = base / 'county_predictions.csv.gz'
    if not q.is_file():
        raise FileNotFoundError('Missing '+str(q)+'; cannot compute verified replay pooled AUC.')
    use = ['snapshot_timestamp', 'commit_hash', 'forecast_week_end',
           'refit_schedule', 'outcome_definition', 'scope',
           'observed_first_case', 'forecast_probability_uniform']
    ys, ps, weeks_found, nrows = [], [], set(), 0
    targets = set(zip(keep['snapshot_timestamp'].astype(str), keep['commit_hash'].astype(str),
                      keep['target'].dt.strftime('%Y-%m-%d')))
    for chunk in pd.read_csv(q, usecols=use, dtype={'commit_hash': 'string'}, chunksize=150000):
        chunk = chunk.loc[chunk.refit_schedule.eq('four_week') &
                          chunk.outcome_definition.eq('snapshot') &
                          chunk.scope.eq('original_33_state_panel')]
        if chunk.empty:
            continue
        keys = list(zip(chunk.snapshot_timestamp.astype(str), chunk.commit_hash.astype(str),
                        chunk.forecast_week_end.astype(str)))
        mask = np.fromiter((k in targets for k in keys), dtype=bool, count=len(keys))
        sub = chunk.loc[mask]
        if len(sub):
            weeks_found.update(sub.forecast_week_end.astype(str))
            ys.append(pd.to_numeric(sub.observed_first_case, errors='raise').to_numpy())
            ps.append(pd.to_numeric(sub.forecast_probability_uniform, errors='raise').to_numpy())
            nrows += len(sub)
    if len(weeks_found) != 31:
        raise ValueError(f'Replay county forecasts matched {len(weeks_found)}/31 selected weeks; check saved source.')
    y, score = np.concatenate(ys), np.concatenate(ps)
    if int(y.sum()) != 143 or not np.isfinite(score).all():
        raise ValueError(f'Replay AUC panel invalid: {int(y.sum())} events, expected 143.')
    auc = float(roc_auc_score(y, score))
    print(f'Historical replay pooled AUC: {auc:.6f} ({nrows:,} selected county-forecasts)')
    if not np.isclose(auc, .846, atol=.002):
        raise ValueError(f'STOP: replay AUC {auc:.6f} does not reproduce the reported ~0.846.')
    return hits, auc, p, q


def texcell(data, k):
    h, pct, lo, hi = data[k]
    return f'{h}/{data["events"]} ({pct:.1f}\\%; {lo:.1f}--{hi:.1f}\\%)'


def main():
    root = get_root()
    national, national_auc, nfile = selected_national(root)
    geographic, gfile, gpfile = selected_geographic(root)
    replay, replay_auc, rfile, rpfile = selected_replay(root)
    frames = [
        ('Primary national test', national, national_auc),
        ('Geographic validation -- regions included in training', geographic['included'][0], geographic['included'][1]),
        ('Geographic validation -- regions excluded from training', geographic['held_out'][0], geographic['held_out'][1]),
        ('Historical surveillance replay', replay, replay_auc),
    ]
    results = []
    for i, (label, frame, auc) in enumerate(frames):
        ci = make_ci(frame, SEED + i)
        r = dict(evaluation=label, events=int(frame.events.sum()), auc=auc,
                 n_forecast_weeks=len(frame), n_bootstrap=N_BOOTSTRAP)
        for name, suffix in [('hit10','10'), ('hit25','25')]:
            h, pct, lo, hi = ci[name]
            r.update({f'hit{suffix}':h, f'capture{suffix}_pct':pct,
                      f'capture{suffix}_ci_lower_pct':lo, f'capture{suffix}_ci_upper_pct':hi})
        results.append(r)
        print(f'{label}: top10 {texcell({**ci,"events":r["events"]},"hit10")}; '
              f'top25 {texcell({**ci,"events":r["events"]},"hit25")}; AUC {auc:.3f}')
    folder = root / 'table2_four_evaluation_settings'
    folder.mkdir(parents=True, exist_ok=True)
    csv = folder / 'table2_four_evaluation_settings.csv'
    tex = folder / 'table2_four_evaluation_settings.tex'
    pd.DataFrame(results).to_csv(csv, index=False)
    lines = [
        r'\begin{table}[!htbp]', r'\centering',
        r'\caption{Performance of the population--distance forecasting model across evaluation settings. The national and geographic evaluations cover weeks 45--91 (190 first reports); the historical surveillance replay uses 31 full-week forecasts issued using archived surveillance records (143 newly appearing county attributions). Geographic validation ranks counties separately within each region, with the region either included in or excluded from model fitting. National and historical-replay rankings are across the study area. Outcomes and ranking procedures differ, limiting direct comparisons. Capture values are counts/total (percentage; 95\% percentile CI), with intervals from 20,000 target-week bootstrap resamples. AUC: area under the receiver operating characteristic curve.}',
        r'\label{tab:forecast_evaluation_settings}', r'\small',
        r'\renewcommand{\arraystretch}{1.15}',
        r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{lccc}', r'\toprule',
        r'Evaluation & Highest-risk 10\% (95\% CI) & Highest-risk 25\% (95\% CI) & AUC \\',
        r'\midrule',
    ]
    for row in results:
        a = (f'{row["hit10"]}/{row["events"]} ({row["capture10_pct"]:.1f}\\%; '
             f'{row["capture10_ci_lower_pct"]:.1f}--{row["capture10_ci_upper_pct"]:.1f}\\%)')
        b = (f'{row["hit25"]}/{row["events"]} ({row["capture25_pct"]:.1f}\\%; '
             f'{row["capture25_ci_lower_pct"]:.1f}--{row["capture25_ci_upper_pct"]:.1f}\\%)')
        lines.append(f'{row["evaluation"]} & {a} & {b} & {row["auc"]:.3f} ' + '\\\\')
    lines += [r'\bottomrule', r'\end{tabular}%', r'}', r'\end{table}']
    tex.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\nVERIFIED SOURCES:')
    for f in [nfile,gfile,gpfile,rfile,rpfile]: print(' ',f)
    print('\nSAVED:',csv,'\nSAVED:',tex)
    print('Overleaf needs booktabs and graphicx packages.')


if __name__ == '__main__':
    main()
