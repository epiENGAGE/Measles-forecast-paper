#!/usr/bin/env python3
"""Compile EVERY existing map forecast (all archived snapshots, model variants) into ONE SQLite database.

Input: MeaslesUS/latent_county_sa_rolling and latent_county_sa_rolling_2d.
No likelihoods, bootstrap, model fitting, or evaluation metadata are exported.
Each model variation and vintage is a gzipped four-column CSV stored in SQLite;
the Shiny app decompresses only the selected slice. Standard-library Python only.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import gzip
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from collections import defaultdict

SOURCE_DIRS = (('rolling_sa', 'latent_county_sa_rolling'),
               ('reentry_2d', 'latent_county_sa_rolling_2d'))
DB_SCHEMA = '''
CREATE TABLE runs (
 run_id INTEGER PRIMARY KEY,
 dataset TEXT NOT NULL,
 forecast_week_end TEXT NOT NULL,
 last_completed_week_end TEXT NOT NULL,
 snapshot_timestamp TEXT NOT NULL,
 commit_hash TEXT NOT NULL,
 refit_schedule TEXT NOT NULL,
 reentry_rule TEXT NOT NULL,
 allocation TEXT NOT NULL,
 county_count INTEGER NOT NULL,
 payload BLOB NOT NULL,
 UNIQUE(dataset, commit_hash, refit_schedule, reentry_rule, allocation)
);
CREATE INDEX runs_lookup ON runs(dataset,refit_schedule,reentry_rule,allocation,snapshot_timestamp);
'''


def normalize_fips(v, path):
    s = str(v).strip()
    if s.endswith('.0'): s = s[:-2]
    if not s.isdigit() or len(s) > 5:
        raise ValueError(f'Bad county FIPS {v!r} in {path}')
    return s.zfill(5)


def probability(v, field, path):
    try: x = float(v)
    except (ValueError, TypeError): raise ValueError(f'Bad {field}: {v!r} in {path}') from None
    if not (0 <= x <= 1): raise ValueError(f'Out-of-range {field}: {v!r} in {path}')
    return str(v).strip()  # Preserve input precision; no rounding.


def make_payload(rows):
    s = io.StringIO(newline='')
    w = csv.writer(s, lineterminator='\n')
    w.writerow(('fips', 'p', 'eligibility', 'in_panel'))
    w.writerows(rows)
    return gzip.compress(s.getvalue().encode('utf-8'), compresslevel=9, mtime=0)


def load_legacy_forecast(path):
    rows, seen = [], set()
    with path.open('r', newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        required = {'fips', 'forecast_probability', 'probability_still_at_risk', 'panel_status'}
        missing = required - set(reader.fieldnames or [])
        if missing: raise ValueError(f'{path} missing map fields: {sorted(missing)}')
        for r in reader:
            fips = normalize_fips(r['fips'], path)
            if fips in seen: raise ValueError(f'Duplicate FIPS {fips} in {path}')
            seen.add(fips)
            p = probability(r['forecast_probability'], 'forecast_probability', path)
            e = probability(r['probability_still_at_risk'], 'probability_still_at_risk', path)
            panel = 1 if r['panel_status'] == 'included_training_panel' else 0
            rows.append((fips, p, e, panel))
    if not rows: raise ValueError(f'Empty forecast file: {path}')
    return len(rows), make_payload(rows)


def timeline_map(root):
    path = root / 'jhu_commit_replay_v2' / 'all_timeline_summary.csv'
    if not path.is_file():
        print('WARNING: no timeline summary; metadata.json will be used for each forecast.')
        return {}
    answer = {}
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'commit_hash', 'snapshot_timestamp', 'last_completed_week_end'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'{path} missing {required - set(reader.fieldnames or [])}')
        for r in reader:
            name = r['commit_hash'] if r['commit_hash'].startswith('simulated_precommit_') else r['commit_hash'][:12]
            # Same folder key can appear in snapshots; choose first matching metadata.
            if name in answer and answer[name]['commit_hash'] != r['commit_hash']:
                raise ValueError(f'Snapshot folder collision for {name}')
            answer[name] = r
    return answer


def metadata(path):
    md = path.parent / 'metadata.json'
    if not md.exists(): return {}
    with md.open(encoding='utf-8') as f: return json.load(f)


def parse_dates(info, src_file, folder):
    if not info: info = metadata(src_file)
    if not info:
        raise ValueError(f'No timeline entry or metadata.json for {folder}; cannot label forecast date.')
    commit = str(info.get('commit_hash') or folder)
    snapshot = str(info.get('snapshot_timestamp') or '')
    last = str(info.get('last_completed_week_end') or '')[:10]
    if not last or not snapshot:
        raise ValueError(f'Missing snapshot or completed-week date for {src_file}')
    target = (dt.date.fromisoformat(last) + dt.timedelta(days=7)).isoformat()
    return target, last, snapshot, commit


def scan_sa_files(root, timeline):
    for dataset, dirname in SOURCE_DIRS:
        base = root / dirname
        if not base.is_dir():
            print('Not found (skipping):', base)
            continue
        files = sorted(base.glob('*/**/county_forecasts.csv'))
        print(f'{dataset}: found {len(files)} saved scenario files in {base}')
        for f in files:
            rel = f.relative_to(base).parts
            # Pattern: snapshot/schedule/prior/county_forecasts.csv (rolling_sa)
            # Or: snapshot/schedule/rule/prior/county_forecasts.csv (reentry_2d)
            if dataset == 'rolling_sa':
                if len(rel) != 4: continue
                folder, cadence, allocation, _ = rel
                rule = 'A_never'
            else:
                if len(rel) != 5: continue
                folder, cadence, rule, allocation, _ = rel
            if cadence not in ('weekly', 'four_week') or allocation not in ('uniform','population','surveillance'):
                continue
            if dataset == 'reentry_2d' and rule not in ('A_never','B_local4','C_local8','D_neighborhood4_hops2'):
                continue
            target, last, stamp, commit = parse_dates(timeline.get(folder), f, folder)
            count, blob = load_legacy_forecast(f)
            yield (dataset, target, last, stamp, commit, cadence, rule, allocation, count, blob)


def load_baseline(path, conn):
    """Stream baseline CSV once; export each saved week as one map payload."""
    grouped = defaultdict(list)
    week_info = {}
    fileopener = gzip.open if path.suffix == '.gz' else open
    with fileopener(path, mode='rt', encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        required = {'week_index','forecast_week_ending','fips','status','probability'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Baseline missing {required - set(reader.fieldnames or [])}')
        for row in reader:
            if row['status'] == 'at_risk' and not row['probability'].strip():
                raise ValueError(f'Missing probability in eligible baseline county: {row}')
            key = row['week_index']
            week_info[key] = row['forecast_week_ending']
            grouped[key].append((normalize_fips(row['fips'],path),
                                 (probability(row['probability'], 'probability', path) if row['probability'].strip() else ''),
                                 '1' if row['status'] == 'at_risk' else '0', 1))
    for week in sorted(grouped, key=lambda k:int(k)):
        date = week_info[week]
        # The sample's forecast_week_ending is the modeled target Friday.
        # This source does not report snapshot availability; mark it explicitly.
        conn.execute('''INSERT INTO runs(dataset, forecast_week_end, last_completed_week_end,
          snapshot_timestamp, commit_hash, refit_schedule, reentry_rule, allocation, county_count, payload)
          VALUES (?,?,?,?,?,?,?,?,?,?)''', ('baseline', date, date, 'Retrospective sample',
          'baseline-week-'+week, 'saved', 'A_never', 'observed', len(grouped[week]), make_payload(grouped[week])))
    return len(grouped)


def copy_baseline(oldpath, newconn):
    old = sqlite3.connect(f'file:{oldpath}?mode=ro', uri=True)
    try:
        for row in old.execute('''SELECT dataset,forecast_week_end,last_completed_week_end,
        snapshot_timestamp,commit_hash,refit_schedule,reentry_rule,allocation,county_count,payload
        FROM runs WHERE dataset='baseline' ORDER BY run_id'''):
            newconn.execute('''INSERT INTO runs(dataset,forecast_week_end,last_completed_week_end,
            snapshot_timestamp,commit_hash,refit_schedule,reentry_rule,allocation,county_count,payload)
            VALUES (?,?,?,?,?,?,?,?,?,?)''', row)
        return newconn.execute("SELECT count(*) FROM runs WHERE dataset='baseline'").fetchone()[0]
    finally: old.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, help='MeaslesUS root containing the two latent_county_sa_rolling* result folders')
    ap.add_argument('--baseline', type=Path, help='Optional original dashboard weekly_risk_predictions.csv[.gz], imported once')
    ap.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'data'/'map_results.sqlite')
    args=ap.parse_args()
    if not args.root and not args.baseline:
        ap.error('Provide --root to compile SA, or --baseline to create an initial dashboard database')
    if args.root and not args.root.is_dir(): ap.error(f'Cannot find --root: {args.root}')
    if args.baseline and not args.baseline.is_file(): ap.error(f'Cannot find --baseline: {args.baseline}')
    out=args.output.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary=out.with_name(out.name+'.building')
    if temporary.exists(): temporary.unlink()
    conn=sqlite3.connect(temporary)
    nsa = 0
    try:
        conn.executescript(DB_SCHEMA)
        if args.baseline:
            baseline = load_baseline(args.baseline,conn)
        elif out.exists():
            baseline = copy_baseline(out,conn)
        else: baseline = 0
        print(f'Included {baseline} original dashboard forecast weeks.')
        if args.root:
            tmap = timeline_map(args.root)
            for row in scan_sa_files(args.root,tmap):
                conn.execute('''INSERT INTO runs(dataset,forecast_week_end,last_completed_week_end,
                    snapshot_timestamp,commit_hash,refit_schedule,reentry_rule,allocation,county_count,payload)
                    VALUES (?,?,?,?,?,?,?,?,?,?)''',row)
                nsa+=1
                if nsa % 100 == 0:
                    conn.commit()
                    print(f'Compiled {nsa} scenario+snapshot maps...', flush=True)
        if not nsa and args.root:
            raise RuntimeError('Found no saved SA county_forecasts.csv files. Original results must be produced first.')
        conn.commit()
        check=conn.execute('PRAGMA integrity_check').fetchone()[0]
        if check != 'ok': raise RuntimeError(f'SQLite integrity check failed: {check}')
        conn.execute('VACUUM')
        conn.close()
        os.replace(temporary,out)
    except BaseException:
        conn.close()
        if temporary.exists(): temporary.unlink()
        raise
    print(f'DONE: {out} ({out.stat().st_size/1048576:.2f} MiB), {baseline} baseline maps and {nsa} SA scenario/snapshot maps.')
    print('This one SQLite file + data/counties.geojson are the ONLY data files needed by app.R.')

if __name__=='__main__': main()
