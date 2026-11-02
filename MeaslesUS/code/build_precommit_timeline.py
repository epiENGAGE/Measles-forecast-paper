"""Extend existing JHU V2 replay with a clearly labeled pre-archive pseudo-prospective backfill.

Run: %run "C:/Users/nj7786/Downloads/MeaslesUS/build_precommit_timeline.py"
By default, derive the typical cadence from the actual JHU commit dates.
Optional: --cadence-days N overrides the observed median (not recommended unless needed).

Does not refit existing actual Git vintages. Synthetic vintages are reconstructed
by truncating dates in the EARLIEST available JHU county CSV, not true point-in-time records.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(r'C:\Users\nj7786\Downloads\MeaslesUS'))
    ap.add_argument('--cadence-days', type=int, default=None)
    ap.add_argument('--min-training-weeks', type=int, default=2)
    ap.add_argument('--overwrite', action='store_true')
    args, _ = ap.parse_known_args()
    if args.cadence_days is not None and args.cadence_days < 1:
        raise ValueError('cadence-days must be positive')
    root = args.root
    script = root / 'code/replay_jhu_commits.py'
    if not script.exists():
        raise FileNotFoundError(f'Place replay_jhu_commits.py in {root}')
    spec = importlib.util.spec_from_file_location('jhu_replay_lib', script)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)

    snap_root = root / 'historical_county_snapshots'
    manifest = pd.read_csv(snap_root / 'snapshot_manifest.csv', dtype={'commit_hash': 'string'})
    manifest = manifest[manifest.source_file == 'measles_county_all_updates.csv'].copy()
    if manifest.empty:
        raise ValueError('No all-updates county snapshot in manifest')
    manifest['sort_dt'] = pd.to_datetime(manifest.snapshot_timestamp, format="mixed", utc=True)
    manifest = manifest.sort_values(['sort_dt','commit_hash'])
    first = manifest.iloc[0]
    first_day = first.sort_dt.date()
    sha = str(first.commit_hash)
    first_csv = snap_root / 'measles_county_all_updates' / f'{first_day:%Y-%m-%d}_{sha[:12]}.csv'
    if not first_csv.exists():
        first_csv = Path(first.snapshot_path)
    if not first_csv.exists():
        raise FileNotFoundError(f'First snapshot not found: {first_csv}')

    earliest = pd.read_csv(first_csv, dtype={'location_id':'string'}, usecols=['location_id','date','value'])
    lid = pd.to_numeric(earliest.location_id, errors='coerce')
    vals = pd.to_numeric(earliest.value, errors='coerce')
    dates = pd.to_datetime(earliest.date,errors='coerce')
    valid = lid.ge(1000) & lid.ne(40109) & vals.gt(0) & dates.notna()
    if not valid.any():
        raise ValueError('First JHU dataset has no usable county case dates')
    first_case = dates[valid].min().date()
    print('First recorded county case date in earliest JHU snapshot:',first_case)
    print('First actual Git commit day:',first_day)
    print('Pseudo-prospective interval: [first case, first Git commit)')
    if first_case >= first_day:
        raise ValueError('No usable time period before first commit')

    static = root/'final'/'ks_latest'
    if not static.exists(): static=root/'ks_latest'
    c = pd.read_pickle(static/'c.pkl').copy().reset_index(drop=True)
    c['fips'] = lib.fips_clean(c.fips)
    D = np.load(static/'D.npy').astype(float)
    n = len(c)
    if D.shape != (n,n): raise ValueError('County distance matrix mismatches county metadata')
    pop = c.E_TOTPOP.to_numpy(float)/1e5
    gamma,tau,alpha,rho = 1.5,3.0,0.5,100.0
    pa = pop**alpha
    K = (D+10.0)**(-gamma)*1e3
    np.fill_diagonal(K,0.0)
    A = pa[:,None]*np.exp(-D/rho)
    np.fill_diagonal(A,0.0)
    Pm = A/(A.sum(axis=0)+pa)[None,:]
    del A
    sys.path.insert(0,str(root/'code'))
    import model

    # Derive a typical update frequency from ACTUAL Git commit dates rather
    # than assume JHU updated fortnightly. Multiple commits on the same day
    # are one publishing day for interval estimation. A median is a cadence
    # approximation, not a claim that historical commits were periodic.
    committed_days = pd.Series(
        pd.to_datetime(manifest['sort_dt'], utc=True).dt.floor('D').unique()
    ).sort_values().reset_index(drop=True)
    gaps = committed_days.diff().dropna().dt.total_seconds().div(86400)
    gaps = gaps[gaps > 0]
    if args.cadence_days is None:
        if gaps.empty:
            raise ValueError(
                'Cannot infer update cadence from fewer than two distinct JHU '
                'commit dates. Supply --cadence-days explicitly.'
            )
        cadence_days = max(1, int(np.rint(gaps.median())))
        cadence_source = 'median gap between distinct observed county-snapshot commit days'
    else:
        cadence_days = args.cadence_days
        cadence_source = 'manual override'
    print(f'Observed gaps between commit days: median={gaps.median() if len(gaps) else float("nan"):.2f} days; '
          f'min={gaps.min() if len(gaps) else float("nan"):.0f}, '
          f'max={gaps.max() if len(gaps) else float("nan"):.0f}; '
          f'n={len(gaps)}')
    print(f'Using simulated pre-commit cadence: every {cadence_days} days ({cadence_source})')

    # Anchor the simulated schedule backward from the first real commit so
    # that the transition doesn't introduce an arbitrary phase shift.
    # Training still uses only completed Friday-ending reporting weeks.
    origins = []
    day = pd.Timestamp(first_day) - pd.Timedelta(days=cadence_days)
    while day.date() >= first_case:
        origins.append(day)
        day -= pd.Timedelta(days=cadence_days)
    origins = sorted(origins)
    output = root/'jhu_commit_replay_v2'
    output.mkdir(parents=True,exist_ok=True)
    synth_rows=[]
    for i,origin in enumerate(origins,1):
        day = origin.date()
        ends = lib.historical_week_ends(day)
        if len(ends)<args.min_training_weeks:
            print(f'[{i}/{len(origins)}] {day}: skipped (too few completed weeks)')
            continue
        pseudo_id = f'simulated_precommit_{day:%Y%m%d}'
        folder = output/pseudo_id
        folder.mkdir(parents=True,exist_ok=True)
        metadata_path = folder/'metadata.json'
        if metadata_path.exists() and not args.overwrite:
            try:
                existing = json.loads(metadata_path.read_text(encoding='utf-8'))
                if (folder/'county_forecasts.csv').exists():
                    synth_rows.append(existing)
                    print(f'[{i}/{len(origins)}] reused {day}')
                    continue
            except (ValueError, OSError): pass
        try:
            cw = lib.build_case_matrix(first_csv,c,ends,day)
            v = lib.build_v2_features(c,cw,K,Pm,tau)
            train = np.flatnonzero(v['lab'])
            events = int(v['y'][train].sum())
            if events == 0:
                print(f'[{i}/{len(origins)}] {day}: skipped (no first reports yet)')
                continue
            M = SimpleNamespace(y=v['y'],P=pop[v['ii']],
                xnc=(c.nc.to_numpy(float)/10)[v['ii']],
                xpl=(c.plain.to_numpy(float)/100)[v['ii']])
            th,nll = model.fit(M,train,v['S'],v['C'],model.VAR['V2'])
            future = np.flatnonzero(v['tt']==v['W'])
            hazards = model.lam(th,v['S'][future],v['C'][future],M.P[future],M.xnc[future],M.xpl[future])
            pred = c.iloc[v['ii'][future]][['fips','state']].copy()
            if 'NAME' in c.columns:
                pred['county_name'] = c.iloc[v['ii'][future]]['NAME'].to_numpy()
            pred['forecast_probability'] = -np.expm1(-hazards)
            pred['risk_rank'] = pred.forecast_probability.rank(method='first',ascending=False).astype(int)
            pred.sort_values('risk_rank').to_csv(folder/'county_forecasts.csv',index=False)
            pd.DataFrame([{'parameter':k,'estimate':float(x)} for k,x in zip(
                ['log_baseline','log_gravity','log_care_flow','population_exponent','noncitizen_effect','plain_effect'],th
            )]).to_csv(folder/'parameters.csv',index=False)
            meta = dict(commit_hash=pseudo_id, snapshot_timestamp=origin.isoformat(),
                last_completed_week_end=ends[-1].date().isoformat(),
                forecast_week_end=(ends[-1]+pd.Timedelta(days=7)).date().isoformat(),
                source_csv=str(first_csv),source_sha256=hashlib.sha256(first_csv.read_bytes()).hexdigest(),
                model='V2 DG+PCS, simulated precommit, fixed hyperparameters',
                gamma=gamma,tau=tau,alpha=alpha,rho=rho,
                N_counties=n,N_training_rows=int(len(train)),N_at_risk_forecast=int(len(future)),
                N_first_report_events_in_snapshot=events,train_negative_log_likelihood=float(nll),
                phase='simulated_precommit',is_actual_git_commit=False, folder=str(folder),
                cadence_days=cadence_days,cadence_source=cadence_source,
                simulation_limitations='Dates and case values taken retrospectively from first committed CSV; historical publication availability is unknowable.'
            )
            metadata_path.write_text(json.dumps(meta,indent=2),encoding='utf-8')
            synth_rows.append(meta)
            print(f'[{i}/{len(origins)}] fitted pseudo-vintage {day}, first reports={events}, at risk={len(future)}',flush=True)
        except Exception as e:
            (folder/'ERROR.txt').write_text(repr(e),encoding='utf-8')
            print(f'[{i}/{len(origins)}] failed {day}: {e}',flush=True)

    old = pd.read_csv(output/'all_commit_summary.csv',dtype={'commit_hash':str})
    old['phase']='actual_jhu_commit'
    old['is_actual_git_commit']=True
    old['folder'] = [str(output/f'{str(t)[:10]}_{str(h)[:12]}') for t,h in zip(old.snapshot_timestamp,old.commit_hash)]
    good = [r for r in synth_rows if (Path(r['folder'])/'county_forecasts.csv').exists()]
    timeline = pd.concat([pd.DataFrame(good),old],ignore_index=True)
    timeline['sort_dt']=pd.to_datetime(timeline.snapshot_timestamp,format="mixed",utc=True)
    timeline=timeline.sort_values(['sort_dt','commit_hash']).drop(columns='sort_dt')
    timeline.to_csv(output/'all_timeline_summary.csv',index=False)
    print(f'\nDone: {len(good)} pre-commit simulated vintages + {len(old)} actual commits.')
    print('Combined index:', output/'all_timeline_summary.csv')

if __name__=='__main__': main()
