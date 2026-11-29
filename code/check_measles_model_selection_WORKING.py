#!/usr/bin/env python3
"""Development-only ACS/SVI model selection and subsequent forward evaluation.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
core = None
FEATURES = None


def find_core(root):
    import importlib.util
    options = [root / 'code' / 'acs_dgpcs_forward_holdout.py',
               root / 'acs_dgpcs_forward_holdout.py',
               HERE / 'acs_dgpcs_forward_holdout.py']
    for path in options:
        if path.is_file():
            spec = importlib.util.spec_from_file_location('acs_dgpcs_forward_holdout', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            print('Using original modeling code:', path, flush=True)
            return module
    raise SystemExit('Cannot find acs_dgpcs_forward_holdout.py. Put this script in MeaslesUS/code or set --project-root to your MeaslesUS directory.')


def project_root(arg):
    if arg:
        return Path(arg).expanduser().resolve()
    for candidate in [HERE.parent, HERE, Path.cwd(), Path.home() / 'Downloads' / 'MeaslesUS']:
        if (candidate / 'ks_latest' / 'cw.npy').is_file() or (candidate / 'final' / 'ks_latest' / 'cw.npy').is_file():
            return candidate.resolve()
    raise SystemExit('Cannot automatically locate MeaslesUS. Supply --project-root "C:\\Users\\nj7786\\Downloads\\MeaslesUS"')



def score_weeks(F, scores, first, last):
    """Score weekly event capture over [first,last), always same risk set."""
    ws = core.weekly_hits(F, scores, first=first)
    ws = ws[ws[:, 0] < last]
    if len(ws) == 0 or int(ws[:, 2].sum()) == 0:
        raise ValueError(f'No observed first reports in weeks {first}..{last-1}')
    events = int(ws[:, 2].sum())
    return {
        'events': events, 'top10_hits': int(ws[:, 3].sum()),
        'top25_hits': int(ws[:, 4].sum()),
        'top10_pct': 100 * ws[:, 3].sum() / events,
        'top25_pct': 100 * ws[:, 4].sum() / events,
    }


def designs():
    names = FEATURES
    choices = [('DG--PCS baseline', [])]
    choices += [(name, [i]) for i, name in enumerate(names)]
    choices += [
        ('ALL ACS variables jointly', list(range(9))),
        ('ALL four SVI themes jointly', list(range(9, 13))),
        ('ALL ACS + SVI jointly', list(range(13))),
    ]
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default=None)
    parser.add_argument('--tag', default='ks_latest')
    parser.add_argument('--panel-dir', default=None, help='Directory containing c.pkl, cw.npy, D.npy, ends.pkl')
    args = parser.parse_args()
    global core, FEATURES
    root = project_root(args.project_root)
    core = find_core(root)
    FEATURES = list(core.FEATURE_LABELS) + list(core.SVI_LABELS)
    print('Project root:', root, flush=True)
    out = root / 'development_only_selection_check'
    out.mkdir(parents=True, exist_ok=True)

    required = ('c.pkl', 'cw.npy', 'D.npy', 'ends.pkl')
    if args.panel_dir:
        panel_dir = Path(args.panel_dir).expanduser().resolve()
    else:
        panel_dir = root / args.tag
        if not all((panel_dir / f).is_file() for f in required) and all((root / 'final' / args.tag / f).is_file() for f in required):
            panel_dir = root / 'final' / args.tag
        if not all((panel_dir / f).is_file() for f in required):
            candidates = []
            # Search project and its parent, accommodating datasets saved next to code.
            for search_root in (root, root.parent):
                if search_root.exists():
                    for f in search_root.rglob('cw.npy'):
                        d = f.parent
                        if all((d / name).is_file() for name in required) and d not in candidates:
                            candidates.append(d)
            if len(candidates) == 1:
                panel_dir = candidates[0]
                print(f'Found saved panel automatically: {panel_dir}', flush=True)
            elif candidates:
                print('Several valid saved panels found:', flush=True)
                for d in candidates:
                    print('  ', d, flush=True)
                raise SystemExit('Rerun with --panel-dir "FULL_PATH_TO_THE_CORRECT_PANEL"')
            else:
                raise SystemExit(
                    'Cannot locate the required saved panel files.\n'
                    'Your ZIP contains code, but not the data files.\n'
                    'Required together: c.pkl, cw.npy, D.npy, ends.pkl\n'
                    'Search your computer for cw.npy and rerun with\n'
                    '  --panel-dir "DIRECTORY_CONTAINING_ALL_FOUR_FILES"\n'
                    'Do not regenerate a different panel just to make the test run.'
                )
    if not all((panel_dir / f).is_file() for f in required):
        raise SystemExit(f'Incomplete panel folder: {panel_dir}\nExpected: {", ".join(required)}')
    c, cw, D, ends = core.load_panel(panel_dir.parent, panel_dir.name)
    if cw.shape[1] < 92:
        raise ValueError('Expected weeks 0--91 in the saved panel.')
    cache_paths = [root / 'acs_dgpcs_audit' / 'ACS_model_covariates_standardized.csv',
                   root / 'final' / 'acs_dgpcs_audit' / 'ACS_model_covariates_standardized.csv']
    xfile = next((p for p in cache_paths if p.is_file()), None)
    if xfile is None:
        matches = list(root.rglob('ACS_model_covariates_standardized.csv'))
        xfile = matches[0] if len(matches) == 1 else cache_paths[0]
    if not xfile.exists():
        raise FileNotFoundError(
            f'Missing {xfile}\nFirst run your existing acs_dgpcs_forward_holdout.py '
            'to generate the standardized ACS/SVI feature cache.')
    print('Using feature cache:', xfile, flush=True)
    xf = pd.read_csv(xfile, dtype={'fips': str})
    cols = [f + '_standardized' for f in FEATURES]
    if not set(cols).issubset(xf.columns):
        raise ValueError('The feature cache does not contain all nine ACS and four SVI columns.')
    xf['fips'] = xf['fips'].str.zfill(5)
    if xf['fips'].duplicated().any():
        raise ValueError('Duplicate FIPS values in covariate file.')
    c = c.copy()
    c['fips'] = core.fips5(c['fips'])
    merged = c[['fips']].merge(xf[['fips'] + cols], on='fips', how='left', validate='one_to_one')
    X = merged[cols].to_numpy(float)
    if not np.isfinite(X).all():
        raise ValueError('Nonfinite or missing covariates after FIPS alignment.')
    F = core.construct_rows(c, cw, D)
    # Keep the original reference model's exposure precision used by validation.
    F['S'] = F['S'].astype(np.float32).astype(float)
    F['C'] = F['C'].astype(np.float32).astype(float)
    Fdev = dict(F, W=45)

    candidates = designs()
    audit = []
    print('\nSTEP 1: Comparing 17 specifications using ONLY forecasting weeks 8--44', flush=True)
    for num, (name, included) in enumerate(candidates, 1):
        print(f'[{num}/{len(candidates)}] {name}', flush=True)
        # Fdev.W=45 makes rolling_fit stop before week 45: candidate comparison
        # never reads any forecast accuracy from the forward holdout.
        raw = core.rolling_fit(Fdev, X, included, name)
        calibrated = core.historical_recalibrate(Fdev, raw)
        metrics = score_weeks(F, calibrated, 8, 45)
        audit.append({'model': name, 'feature_indices': ','.join(map(str, included)),
                      'n_features': len(included), **metrics})
    ranking = pd.DataFrame(audit).sort_values(
        ['top10_hits', 'top25_hits', 'n_features', 'model'],
        ascending=[False, False, True, True], kind='stable').reset_index(drop=True)
    ranking.to_csv(out / 'development_weeks_8_44_all_models.csv', index=False)
    print('\nDEVELOPMENT-ONLY RANKING (8--44):')
    print(ranking[['model', 'events', 'top10_hits', 'top10_pct', 'top25_hits',
                   'top25_pct']].to_string(index=False, float_format=lambda x: f'{x:.2f}'))

    winner = ranking.iloc[0]
    selected_name = str(winner['model'])
    selected = dict(candidates)[selected_name]
    print(f'\nSELECTED USING WEEKS 8--44 ONLY: {selected_name}', flush=True)

    print('\nSTEP 2: Forward evaluation of just the selected specification and baseline (45--91)', flush=True)
    hold = []
    for name, included in [('DG--PCS baseline', []), (selected_name, selected)]:
        if any(row['model'] == name for row in hold):
            continue
        raw = core.rolling_fit(F, X, included, name)
        calibrated = core.historical_recalibrate(F, raw)
        met = score_weeks(F, calibrated, 45, 92)
        hold.append({'model': name, 'selected_using': 'weeks 8--44', **met})
    hd = pd.DataFrame(hold)
    hd.to_csv(out / 'forward_weeks_45_91_selected_vs_baseline.csv', index=False)
    print('\nFORWARD HOLDOUT (45--91):')
    print(hd.to_string(index=False, float_format=lambda x: f'{x:.2f}'))

    if len(hd) == 2:
        b, s = hd.iloc[0], hd.iloc[1]
        print(f'\nSelected-model improvement: {s.top10_pct-b.top10_pct:+.2f} percentage points (top 10%)')
        print(f'Selected-model improvement: {s.top25_pct-b.top25_pct:+.2f} percentage points (top 25%)')
        if int(b.events) == 190 and int(b.top10_hits) == 98 and int(b.top25_hits) == 148:
            print('REFERENCE CHECK: Baseline matches manuscript 98/190 and 148/190.')
        else:
            print('WARNING: Baseline DOES NOT match manuscript 98/190 and 148/190.')
            print('Reconcile data/optimizer/calibration before interpreting the comparison.')

    print('\nSaved to:', out)
    print('IMPORTANT: This is a retrospective check, NOT a new independent test.')

if __name__ == '__main__':
    main()
