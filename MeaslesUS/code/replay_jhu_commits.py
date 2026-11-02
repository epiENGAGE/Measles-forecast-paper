"""Replay the original DG+PCS (V2) hazard model at each archived JHU Git commit.

Run from Jupyter:
    %run "C:/Users/nj7786/Downloads/MeaslesUS/replay_jhu_commits.py"

Or terminal:
    python replay_jhu_commits.py --root "C:/Users/nj7786/Downloads/MeaslesUS"

Defaults to the fixed, explicitly declared V2 spatial hyperparameters used in
measles_rebuild.py (gamma=1.5, tau=3, alpha=.5, rho=100). Re-estimates ALL
six V2 likelihood coefficients independently for each commit. This does NOT
reproduce original per-vintage hyperparameter grid tuning, rolling evaluation,
calibration, or the full V0-V3b suite.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def fips_clean(s):
    return s.astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(5)


def historical_week_ends(commit_date):
    # Fixed Friday grid, avoids changing bins when JHU commits on another weekday.
    cutoff = pd.Timestamp(commit_date).normalize()
    return pd.date_range('2025-01-03', cutoff, freq='7D')


def build_case_matrix(csv_path, counties, ends, cut_date):
    n, W = len(counties), len(ends)
    a = pd.read_csv(csv_path, dtype={'location_id': 'string'})
    required = {'location_id', 'date', 'value'}
    if not required.issubset(a.columns):
        raise ValueError(f'{csv_path.name}: missing {required - set(a.columns)}')
    a['date'] = pd.to_datetime(a['date'], errors='coerce')
    a['value'] = pd.to_numeric(a['value'], errors='coerce')
    lid = pd.to_numeric(a['location_id'], errors='coerce')
    # Same county exclusions as panel.py; restrict to completed reporting weeks
    # and never use events dated after Git publication date.
    a = a.loc[lid.ge(1000) & lid.ne(40109) & a.value.gt(0) &
              a.date.notna() & a.date.le(ends[-1]) &
              a.date.le(pd.Timestamp(cut_date).normalize())].copy()
    a['fips'] = fips_clean(a.location_id)
    mapping = {x: i for i, x in enumerate(counties.fips)}
    a['i'] = a.fips.map(mapping)
    a = a[a.i.notna()]
    # Assign observations to fixed week-ended-Friday bins. Observations before
    # first week end are placed in the first reporting week, as in panel.py.
    days = (a.date - ends[0]).dt.days.to_numpy()
    w = np.clip(np.ceil(days / 7).astype(int), 0, W - 1)
    cw = np.zeros((n, W), dtype=np.float64)
    np.add.at(cw, (a.i.to_numpy(dtype=int), w), a.value.to_numpy(float))
    return cw


def build_v2_features(c, cw, K, Pm, decay_tau):
    n, W = cw.shape
    # R[:,t] uses only past weeks 0..t-1.
    R = np.zeros((n, W + 1), dtype=np.float64)
    for t in range(1, W + 1):
        for lag in range(1, min(8, t) + 1):
            R[:, t] += cw[:, t - lag] * np.exp(-(lag - 1) / decay_tau)
    S = K @ R
    C = Pm @ R
    prior = np.column_stack((np.zeros(n), np.cumsum(cw, axis=1)))
    first = np.where((cw > 0).any(axis=1), (cw > 0).argmax(axis=1), -1)
    # At-risk rows include county-weeks up to (but not including) first-report
    # week; week W is prospective and labels are unavailable.
    rr_t, rr_i, rr_y, rr_S, rr_C = [], [], [], [], []
    for t in range(W + 1):
        ii = np.flatnonzero(prior[:, t] == 0)
        rr_t.append(np.full(len(ii), t, dtype=int))
        rr_i.append(ii)
        rr_y.append((first[ii] == t).astype(float) if t < W else np.zeros(len(ii)))
        rr_S.append(S[ii, t])
        rr_C.append(C[ii, t])
    out = {key: np.concatenate(parts) for key, parts in
           [('tt', rr_t), ('ii', rr_i), ('y', rr_y),
            ('S', rr_S), ('C', rr_C)]}
    out['lab'] = out['tt'] < W
    out['W'] = W
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(r'C:\Users\nj7786\Downloads\MeaslesUS'))
    p.add_argument('--min-training-weeks', type=int, default=8)
    p.add_argument('--gamma', type=float, default=1.5)
    p.add_argument('--tau', type=float, default=3.0)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--rho', type=float, default=100.0)
    p.add_argument('--overwrite', action='store_true')
    args, _ = p.parse_known_args()  # Jupyter/IPython toleration
    root = args.root
    indir = root / 'historical_county_snapshots'
    manifest = indir / 'snapshot_manifest.csv'
    out = root / 'jhu_commit_replay_v2'
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / 'code'))
    import model

    # Identical static county definitions and geography as your existing model.
    static = root / 'final' / 'ks_latest'
    if not static.exists():
        static = root / 'ks_latest'
    if not (static / 'c.pkl').exists():
        raise FileNotFoundError('Could not find ks_latest/c.pkl')
    c = pd.read_pickle(static / 'c.pkl').copy().reset_index(drop=True)
    c['fips'] = fips_clean(c.fips)
    D = np.load(static / 'D.npy').astype(float)
    n = len(c)
    if D.shape != (n, n):
        raise ValueError('County distance matrix does not match county metadata')
    pop = c.E_TOTPOP.to_numpy(float) / 1e5
    pa = pop ** args.alpha
    K = (D + 10.0) ** (-args.gamma) * 1e3
    np.fill_diagonal(K, 0.0)
    A = pa[:, None] * np.exp(-D / args.rho)
    np.fill_diagonal(A, 0.0)
    Pm = A / (A.sum(axis=0) + pa)[None, :]
    del A

    if not manifest.exists():
        raise FileNotFoundError(f'Missing {manifest}')
    entries = pd.read_csv(manifest, dtype={'commit_hash': str})
    entries = entries[entries.source_file == 'measles_county_all_updates.csv'].copy()
    if len(entries) == 0:
        raise ValueError('No county all-updates snapshots listed in manifest')
    entries = entries.sort_values(['snapshot_timestamp', 'commit_hash'])
    summary_rows = []
    for j, row in enumerate(entries.itertuples(index=False), start=1):
        sha = str(row.commit_hash)
        stamp = pd.Timestamp(row.snapshot_timestamp)
        datestr = stamp.strftime('%Y-%m-%d')
        ends = historical_week_ends(stamp.date())
        result_dir = out / f'{datestr}_{sha[:12]}'
        result_dir.mkdir(parents=True, exist_ok=True)
        meta_path = result_dir / 'metadata.json'
        if meta_path.exists() and not args.overwrite:
            print(f'[{j}/{len(entries)}] Skipping existing {result_dir.name}')
            try:
                summary_rows.append(json.loads(meta_path.read_text(encoding='utf-8')))
            except Exception:
                pass
            continue
        path = indir / 'measles_county_all_updates' / f'{datestr}_{sha[:12]}.csv'
        if not path.exists():
            print(f'[{j}/{len(entries)}] MISSING {path}; skipped')
            continue
        if len(ends) < args.min_training_weeks:
            print(f'[{j}/{len(entries)}] Insufficient weeks at {datestr}; skipped')
            continue
        print(f'[{j}/{len(entries)}] Fitting vintage {datestr} {sha[:12]} ({len(ends)} weeks)', flush=True)
        try:
            cw = build_case_matrix(path, c, ends, stamp.date())
            v = build_v2_features(c, cw, K, Pm, args.tau)
            from types import SimpleNamespace
            M = SimpleNamespace(
                y=v['y'], P=pop[v['ii']],
                xnc=(c.nc.to_numpy(float) / 10)[v['ii']],
                xpl=(c.plain.to_numpy(float) / 100)[v['ii']]
            )
            train = np.flatnonzero(v['lab'])
            th, nll = model.fit(M, train, v['S'], v['C'], model.VAR['V2'])
            future = np.flatnonzero(v['tt'] == v['W'])
            hazards = model.lam(th, v['S'][future], v['C'][future],
                                M.P[future], M.xnc[future], M.xpl[future])
            scores = -np.expm1(-hazards)
            pred = c.iloc[v['ii'][future]][['fips', 'state']].copy()
            if 'NAME' in c.columns:
                pred['county_name'] = c.iloc[v['ii'][future]]['NAME'].to_numpy()
            pred['forecast_probability'] = scores
            pred['risk_rank'] = pred.forecast_probability.rank(method='first', ascending=False).astype(int)
            pred = pred.sort_values('risk_rank')
            pred.to_csv(result_dir / 'county_forecasts.csv', index=False)
            pd.DataFrame([{'parameter': k, 'estimate': float(x)} for k, x in zip(
                ['log_baseline', 'log_gravity', 'log_care_flow',
                 'population_exponent', 'noncitizen_effect', 'plain_effect'], th
            )]).to_csv(result_dir / 'parameters.csv', index=False)
            meta = {
                'commit_hash': sha,
                'snapshot_timestamp': str(stamp),
                'last_completed_week_end': ends[-1].date().isoformat(),
                'forecast_week_end': (ends[-1] + pd.Timedelta(days=7)).date().isoformat(),
                'source_csv': str(path),
                'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'model': 'V2 DG+PCS (fixed prespecified hyperparameters; refit per commit)',
                'gamma': args.gamma, 'tau': args.tau,
                'alpha': args.alpha, 'rho': args.rho,
                'N_counties': int(n), 'N_training_rows': int(len(train)),
                'N_at_risk_forecast': int(len(future)),
                'N_first_report_events_in_snapshot': int(v['y'][train].sum()),
                'train_negative_log_likelihood': float(nll)
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
            summary_rows.append(meta)
        except Exception as e:
            (result_dir / 'ERROR.txt').write_text(repr(e), encoding='utf-8')
            print(f'  FAILED: {e}', flush=True)
    pd.DataFrame(summary_rows).to_csv(out / 'all_commit_summary.csv', index=False)
    print(f'\nFinished: {len(summary_rows)} model vintages saved under {out}')


if __name__ == '__main__':
    main()
