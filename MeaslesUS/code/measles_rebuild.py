#!/usr/bin/env python3
"""Rebuild missing historical-snapshot DG+PCS predictions, then create Figure 2.

RUN FROM THE MeaslesUS PROJECT DIRECTORY IN SPYDER:
    %run code/rebuild_vintage_and_figure2.py ks_latest

INPUTS ALREADY PRESENT IN THE USER'S INVENTORY:
    ks_latest/c.pkl, ks_latest/cw.npy, ks_latest/D.npy,
    ks_latest/ends.pkl, ks_latest/results.pkl
    code/model.py, code/figure2_measles_maps_publication.py

Automatically fetches historical county-report versions from the PUBLIC
CSSEGISandData/measles_data GitHub repository. If Git is installed, clones
its history to vintage/measles_git_history; otherwise downloads dated revisions
through GitHub's public API. Downloaded revisions are cached.

Outputs:
    vintage/snaps.pkl
    vintage/vintage_results.pkl
    figures_publication/Figure2_DG_PCS_forecast_maps.{pdf,svg,png}
    figures_publication/Figure2_DG_PCS_map_counts.csv

Only the V2 (DG+PCS) model is refitted; the original other models are NOT needed.
The code follows the supplied original snap.py and vintage.py definitions,
but reads static county data from the available ks_latest/ panel, which shares
the county definitions with the missing jhu_raw/ panel.

Dependencies: pandas, numpy, matplotlib, scipy, scikit-learn (already required
by the user's existing code/model.py). No geopandas/shapely/pyproj.

A strict numerical audit checks the historical Week 90 map against the boss's
reference (1,827 at-risk counties; 19 events; 12 top-decile hits). If the public
repository history has since changed or the files are inconsistent, STOP and
report the discrepancy rather than silently producing a mismatched figure.
"""
from __future__ import annotations

import argparse
import bisect
import io
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

REMOTE_GIT = 'https://github.com/CSSEGISandData/measles_data.git'
REMOTE_API = 'https://api.github.com/repos/CSSEGISandData/measles_data'
REMOTE_RAW = 'https://raw.githubusercontent.com/CSSEGISandData/measles_data'
DATA_FILENAME = 'measles_county_all_updates.csv'
EXPECTED_WEEK_90 = (1827, 19, 12)
WEEK_TO_MAP = 90


def fips_array(values):
    return pd.Series(values).astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(5).to_numpy()


def load_static(panel_dir):
    required = ('c.pkl', 'cw.npy', 'D.npy', 'ends.pkl', 'results.pkl')
    miss = [str(panel_dir / x) for x in required if not (panel_dir / x).is_file()]
    if miss:
        raise FileNotFoundError('Missing baseline project files:\n' + '\n'.join(miss))
    c = pd.read_pickle(panel_dir / 'c.pkl')
    cw = np.load(panel_dir / 'cw.npy')
    D = np.load(panel_dir / 'D.npy').astype(np.float64)
    ends = pd.to_datetime(pd.read_pickle(panel_dir / 'ends.pkl'))
    fips = fips_array(c['fips'])
    n, W = cw.shape
    if len(fips) != n or D.shape != (n, n) or W != len(ends):
        raise ValueError('c.pkl, cw.npy, D.npy, and ends.pkl do not agree on county/week dimensions.')
    if W != 92 or n != 2153:
        raise ValueError(f'Expected 2153 counties/92 weeks, found {n} counties/{W} weeks. Check your dataset tag.')
    if len(set(fips)) != n:
        raise ValueError('Duplicate FIPS in c.pkl.')
    for col in ('E_TOTPOP', 'state', 'nc', 'plain'):
        if col not in c.columns:
            raise ValueError(f'Column {col!r} is missing from the saved county table.')
    print(f'Validated existing panel: {n:,} counties, {W} weeks; final Friday {ends[-1].date()}', flush=True)
    return c, cw, D, ends, fips


def _git(args, cwd=None):
    p = subprocess.run(['git', *args], cwd=cwd, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError('Git command failed: git ' + ' '.join(args) + '\n' + p.stderr.strip())
    return p.stdout


def prepare_git_checkout(vintage_dir, given_repo=None):
    if given_repo is not None:
        repo = given_repo.resolve()
        if not (repo / '.git').exists():
            raise FileNotFoundError(f'--git-repo does not contain a .git directory: {repo}')
        return repo
    if shutil.which('git') is None:
        print('Git is not installed; using GitHub HTTPS revision downloads.', flush=True)
        return None
    repo = vintage_dir / 'measles_git_history'
    if (repo / '.git').exists():
        print('Using existing local GitHub revision history:', repo, flush=True)
        return repo
    if repo.exists() and any(repo.iterdir()):
        print('Git checkout directory already contains files but no .git; using HTTPS downloads.', flush=True)
        return None
    print('Cloning PUBLIC historical JHU surveillance repository once ...', flush=True)
    try:
        _git(['clone', '--quiet', REMOTE_GIT, str(repo)])
        print('Historical Git checkout saved:', repo, flush=True)
        return repo
    except Exception as exc:
        print('Git clone was unavailable; switching to GitHub HTTPS snapshots.', str(exc)[:260], flush=True)
        return None


def http_get(url):
    req = Request(url, headers={
        'User-Agent': 'CountyMeaslesHistoricalFigure/1.0',
        'Accept': 'application/vnd.github+json' if 'api.github.com' in url else '*/*',
    })
    try:
        with urlopen(req, timeout=35) as resp:
            return resp.read()
    except HTTPError as exc:
        raise RuntimeError(f'HTTP {exc.code} retrieving {url}. GitHub may be rate-limiting your IP. '
                           'Install Git for Windows or wait for the public API limit to reset.') from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f'Could not reach GitHub for historical surveillance data: {exc}') from exc


def get_api_history(vintage_dir):
    cache = vintage_dir / 'github_commit_history.json'
    if cache.is_file():
        info = json.loads(cache.read_text(encoding='utf-8'))
    else:
        info = []
        for page in range(1, 11):
            url = f'{REMOTE_API}/commits?path={DATA_FILENAME}&per_page=100&page={page}'
            records = json.loads(http_get(url).decode('utf-8'))
            if not isinstance(records, list):
                raise RuntimeError('Unexpected GitHub API response for repository commit history.')
            for record in records:
                info.append({'sha': record['sha'], 'date': record['commit']['committer']['date']})
            if len(records) < 100:
                break
        if not info:
            raise RuntimeError('GitHub returned no historical revisions for the JHU county file.')
        cache.write_text(json.dumps(info, indent=2), encoding='utf-8')
    dated = sorted((datetime.fromisoformat(i['date'].replace('Z', '+00:00')), i['sha']) for i in info)
    print(f'Available historical JHU county-file revisions from API: {len(dated)}', flush=True)
    return dated


def git_file_at(repo, cut):
    # Identical revision selection rule to the uploaded snap.py.
    day = cut.strftime('%Y-%m-%d %H:%M +0000')
    sha = _git(['-C', str(repo), 'rev-list', '-1', '--before=' + day,
                'HEAD', '--', DATA_FILENAME]).strip()
    if not sha:
        return None, None
    return sha, lambda: _git(['-C', str(repo), 'show', f'{sha}:{DATA_FILENAME}']).encode('utf-8')


def api_file_at(history, vintage_dir, cut):
    i = bisect.bisect_right(history, (cut, '\uffff')) - 1
    if i < 0:
        return None, None
    sha = history[i][1]
    cached_file = vintage_dir / 'snapshot_csv_cache' / (sha + '.csv')
    def fetch():
        if cached_file.is_file():
            return cached_file.read_bytes()
        data = http_get(f'{REMOTE_RAW}/{sha}/{DATA_FILENAME}')
        cached_file.parent.mkdir(parents=True, exist_ok=True)
        cached_file.write_bytes(data)
        return data
    return sha, fetch


def snapshot_matrix(data, fips_to_idx, first_end, n, W):
    # Reproduce snap.py: same filters, FIPS map, report-week indexing, and clip.
    try:
        df = pd.read_csv(io.BytesIO(data), parse_dates=['date'])
    except Exception as exc:
        raise ValueError('Could not parse JHU historical county CSV.') from exc
    for col in ('location_id', 'date', 'value'):
        if col not in df.columns:
            raise ValueError(f'Surveillance revision missing required column {col}.')
    location_id = pd.to_numeric(df['location_id'], errors='coerce')
    values = pd.to_numeric(df['value'], errors='coerce')
    valid = location_id.ge(1000) & location_id.ne(40109) & values.gt(0) & df['date'].notna()
    sub = df.loc[valid, ['date']].copy()
    sub['fips'] = location_id.loc[valid].astype(np.int64).astype(str).str.zfill(5)
    sub['value'] = values.loc[valid].astype(float)
    sub['i'] = sub['fips'].map(fips_to_idx)
    sub = sub[sub['i'].notna()]
    diffs = (sub['date'] - pd.Timestamp(first_end)).dt.days.to_numpy()
    indices = np.clip(np.ceil(diffs / 7.).astype(int), 0, W-1)
    cw = np.zeros((n, W), dtype=np.float64)
    np.add.at(cw, (sub['i'].astype(int).to_numpy(), indices), sub['value'].to_numpy())
    return cw


def rebuild_snaps(vintage_dir, repo, ends, fips, n, W):
    target = vintage_dir / 'snaps.pkl'
    if target.is_file():
        obj = pd.read_pickle(target)
        snaps = obj['snaps']
        if snaps and max(snaps) == W and all(v.shape == (n, W) for v in snaps.values()):
            print(f'Reusing existing {target}: {len(snaps)} weekly snapshots.', flush=True)
            return snaps
        print('Existing snapshots incompatible; rebuilding.', flush=True)
    dates = None if repo is not None else get_api_history(vintage_dir)
    fips_to_idx = dict(zip(fips, range(n)))
    cache = {}
    info = []
    snaps = {}
    for t in range(1, W+1):
        cut = pd.Timestamp(ends[t-1]).to_pydatetime().replace(tzinfo=timezone.utc, hour=23, minute=59, second=0)
        sha, fetch = (git_file_at(repo, cut) if repo is not None
                      else api_file_at(dates, vintage_dir, cut))
        if sha is None:
            info.append((t, None, None))
            continue
        if sha not in cache:
            cache[sha] = snapshot_matrix(fetch(), fips_to_idx, ends[0], n, W)
        snaps[t] = cache[sha]
        info.append((t, sha[:8], cut.date().isoformat()))
        if t % 10 == 0 or t == W:
            print(f'  snapshot weeks processed: {t}/{W}; distinct file revisions: {len(cache)}', flush=True)
    if not snaps or not (90 in snaps and 91 in snaps):
        raise RuntimeError('Archived surveillance revisions do not cover weeks 90 and 91; cannot reconstruct the map.')
    pd.to_pickle({'snaps': snaps, 'info': info}, target)
    print(f'Saved {target}; {len(snaps)} snapshot origins and {len(cache)} distinct revisions.', flush=True)
    return snaps


def build_vintage_v2(panel_dir, vintage_dir, c, D, ends, fips, snaps):
    # Exact V2 feature construction from the uploaded vintage.py; no hindsight
    # Kansas fills are used in the surveillance exposures or labels.
    n, W = len(fips), len(ends)
    pop = c['E_TOTPOP'].to_numpy(dtype=float) / 1e5
    print('Building snapshot-specific DG and PCS exposures ...', flush=True)
    K = (D + 10.) ** (-1.5) * 1e3
    np.fill_diagonal(K, 0.)
    pa = pop ** .5
    A = pa[:, None] * np.exp(-D / 100.)
    np.fill_diagonal(A, 0.)
    Pm = A / (A.sum(axis=0) + pa)[None, :]
    rows = {'tt': [], 'ii': [], 'y': [], 'S': [], 'C': [], 'd1': []}
    for index, t in enumerate(sorted(k for k in snaps if k <= W), start=1):
        cw = snaps[t]
        known = cw[:, :t].sum(axis=1) > 0
        ar = np.flatnonzero(~known)
        R = np.zeros(n, dtype=float)
        for lag in range(1, 9):
            if t-lag >= 0:
                R += cw[:, t-lag] * np.exp(-(lag-1) / 3.)
        Sg, Cg = K @ R, Pm @ R
        rec = np.flatnonzero(cw[:, max(0, t-3):t].sum(axis=1) > 0)
        if len(rec):
            Dr = D[np.ix_(ar, rec)].copy()
            Dr[Dr == 0] = np.inf
            d1 = Dr.min(axis=1)
        else:
            d1 = np.full(len(ar), 3000., dtype=float)
        nxt = (snaps[t+1][:, :t+1].sum(axis=1) > 0) if t < W and (t+1) in snaps else None
        labels = nxt[ar].astype(float) if nxt is not None else np.zeros(len(ar), dtype=float)
        rows['tt'].append(np.full(len(ar), t, dtype=int))
        rows['ii'].append(ar)
        rows['y'].append(labels)
        rows['S'].append(Sg[ar])
        rows['C'].append(Cg[ar])
        rows['d1'].append(d1)
        if index % 10 == 0 or t == W:
            print(f'  features computed to origin week {t}/{W}', flush=True)
    del A, Pm, K
    arrays = {k: np.concatenate(v) for k, v in rows.items()}
    tt, ii, y = arrays['tt'], arrays['ii'], arrays['y']
    mask = tt < W
    print(f'Snapshot feature panel: {len(tt):,} rows; {int(y[mask].sum())} first reports', flush=True)

    # Original model.py already exists, and provides the exact likelihood,
    # L-BFGS-B optimizer, and V2 hazard formula. Import it without constructing
    # the very expensive full Panel for all the unused model variants.
    sys.path.insert(0, str(panel_dir.parent / 'code'))
    import model  # from the user's original code/model.py
    from types import SimpleNamespace
    V = SimpleNamespace()
    V.tt, V.ii, V.y, V.lab = tt, ii, y, mask
    V.reg = c['state'].isin(['TX', 'NM', 'KS']).to_numpy()[ii]
    V.P = pop[ii]
    V.xnc = (c['nc'].to_numpy(dtype=float) / 10.)[ii]
    V.xpl = (c['plain'].to_numpy(dtype=float) / 100.)[ii]
    V.rnd = np.random.default_rng(1).random(len(tt))
    V.d1 = arrays['d1']
    Sx, Cx = arrays['S'], arrays['C']
    pred = np.full(len(tt), np.nan)
    theta = None
    print('Re-estimating ONLY DG+PCS (V2) at four-week origins ...', flush=True)
    for t0 in range(34, W, 4):
        train = np.flatnonzero(mask & (tt < t0))
        test = np.flatnonzero((tt >= t0) & (tt < min(t0+4, W)))
        if not len(train) or not len(test):
            raise ValueError(f'No historical training or test rows at origin {t0}.')
        theta, objective = model.fit(V, train, Sx, Cx, model.VAR['V2'], x0=theta)
        pred[test] = 1 - np.exp(-model.lam(theta, Sx[test], Cx[test],
                                          V.P[test], V.xnc[test], V.xpl[test]))
        print(f'  origin {t0:2d}: training={len(train):,}, predictions={len(test):,}, '
              f'likelihood={objective:.2f}', flush=True)

    def week_counts(week):
        k = np.flatnonzero(tt == week)
        if not len(k):
            raise RuntimeError(f'No historical data for week {week}.')
        scores = pred[k]
        if not np.isfinite(scores).all():
            raise RuntimeError(f'Missing prediction values at week {week}.')
        order = np.lexsort((np.random.default_rng(1).random(len(k)), -scores))
        hits = int(y[k[order[:math.ceil(.1*len(k))]]].sum())
        return len(k), int(y[k].sum()), hits

    observed = week_counts(WEEK_TO_MAP)
    print(f'Week 90 validation: risk set = {observed[0]:,}; observed events = {observed[1]}; '
          f'captured in top 10% = {observed[2]}', flush=True)
    target = vintage_dir / 'vintage_results.pkl'
    if observed != EXPECTED_WEEK_90:
        raise RuntimeError(
            f'The reconstructed historical-snapshot panel differs from your boss\'s report.\n'
            f'Expected {EXPECTED_WEEK_90}, got {observed}.\n'
            'The script has NOT saved vintage_results.pkl or drawn a potentially misleading figure.\n'
            'Please send the console output for diagnosis.')

    out = {
        'V': {'tt': tt, 'ii': ii, 'y': y, 'lab': mask,
              'reg': V.reg, 'rnd': V.rnd, 'P': V.P},
        'preds': {'V2': pred},
        'bench': {'B1 population rank': V.P.copy(),
                  'B2 nearest recent case (distance)': -V.d1},
    }
    pd.to_pickle(out, target)
    print('Saved verified historical model predictions:', target, flush=True)
    return target


def run_figure(root, tag):
    # Import (rather than re-run from the shell) the already provided plotting
    # script in the user's code/ directory, with its normal argument parser.
    sys.path.insert(0, str(root / 'code'))
    import figure2_measles_maps_publication as figcode
    old_argv = sys.argv
    try:
        sys.argv = [str(root / 'code' / 'figure2_measles_maps_publication.py'), tag,
                    '--project-root', str(root)]
        figcode.main()
    finally:
        sys.argv = old_argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag', nargs='?', default='ks_latest')
    parser.add_argument('--project-root', type=Path, default=None)
    parser.add_argument('--git-repo', type=Path, default=None,
                        help='Use a pre-existing full local Git clone of CSSEGISandData/measles_data.')
    parser.add_argument('--no-plot', action='store_true',
                        help='Build the saved vintage data without making the figure.')
    args = parser.parse_args()
    root = args.project_root.resolve() if args.project_root else Path(__file__).resolve().parent.parent
    panel_dir = root / args.tag
    vintage_dir = root / 'vintage'
    vintage_dir.mkdir(exist_ok=True, parents=True)
    print('\nProject root:', root, '\nDataset:', args.tag, flush=True)
    c, cw, D, ends, fips = load_static(panel_dir)
    vintage_target = vintage_dir / 'vintage_results.pkl'
    if vintage_target.is_file():
        print('Historical predictions are already present:', vintage_target, flush=True)
    else:
        repo = prepare_git_checkout(vintage_dir, args.git_repo)
        snaps = rebuild_snaps(vintage_dir, repo, ends, fips, len(fips), len(ends))
        build_vintage_v2(panel_dir, vintage_dir, c, D, ends, fips, snaps)
    if not args.no_plot:
        run_figure(root, args.tag)
    print('\nDONE.', flush=True)


if __name__ == '__main__':
    main()
