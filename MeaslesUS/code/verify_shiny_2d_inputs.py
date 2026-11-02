"""Check that the saved 2D output layout matches the accompanying Shiny app.
No additional Python packages required.  Does not rerun the forecasts.
"""
import argparse
import csv
from pathlib import Path

RULES = ('A_never', 'B_local4', 'C_local8', 'D_neighborhood4_hops2')
ALLOCS = ('uniform', 'population', 'surveillance')
CADENCES = ('weekly', 'four_week')
REQ_FORECAST = {'fips', 'forecast_probability', 'risk_rank', 'probability_still_at_risk'}
REQ_POINTS = {'commit_hash', 'snapshot_timestamp', 'reentry_rule', 'refit_schedule',
              'scenario', 'outcome_definition', 'scope', 'top10_capture', 'top25_capture', 'auc'}
REQ_EVENTS = {'commit_hash', 'fips', 'event_type', 'reentry_rule', 'refit_schedule',
              'outcome_definition', 'scope', 'in_top10_uniform', 'in_top25_uniform',
              'in_top10_population', 'in_top25_population', 'in_top10_surveillance',
              'in_top25_surveillance'}


def header(path):
    import gzip
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt', encoding='utf-8-sig', newline='') as f:
        return set(next(csv.reader(f)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, type=Path, help='MeaslesUS project folder')
    args = p.parse_args()
    root = args.root
    timeline = root/'jhu_commit_replay_v2'/'all_timeline_summary.csv'
    out = root/'latent_county_sa_rolling_2d'
    if not timeline.exists():
        raise SystemExit(f'MISSING timeline: {timeline}')
    with timeline.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    print('Timeline rows:', len(rows))
    if not rows:
        raise SystemExit('Timeline has no timestamps')
    for row in (rows[0], rows[-1]):
        commit = row['commit_hash']
        name = commit if commit.startswith('simulated_precommit_') else commit[:12]
        found = 0; missing = []
        for cadence in CADENCES:
            for rule in RULES:
                for alloc in ALLOCS:
                    fp = out/name/cadence/rule/alloc/'county_forecasts.csv'
                    if fp.exists():
                        found += 1
                        absent = REQ_FORECAST - header(fp)
                        if absent: print('  INVALID columns', fp, sorted(absent))
                    else:
                        missing.append(str(fp.relative_to(out)))
        print(f'{name}: {found}/24 saved 2D forecasts')
        for path in missing[:3]: print('  Missing:',path)
        if len(missing) > 3: print('  ... and', len(missing)-3, 'more')
    evdir = out/'timestamp_evaluation'
    for file,required in [('point_performance.csv', REQ_POINTS),
                           ('episode_events.csv.gz', REQ_EVENTS),
                           ('aggregate_performance_and_95pct_CI.csv', set()),
                           ('aggregate_paired_allocation_differences_and_95pct_CI.csv', set())]:
        path = evdir/file
        if not path.exists(): print('MISSING evaluation:',path)
        else:
            absent = required-header(path)
            print('Evaluation:',file,'OK' if not absent else f'MISSING COLUMNS {sorted(absent)}')


if __name__ == '__main__':
    main()
