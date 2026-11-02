#!/usr/bin/env python3
"""
Exploratory ACS predictor audit against the manuscript's DG--PCS reference model.

Usage (from MeaslesUS project root, script in ./code/):
    python code/acs_dgpcs_forward_holdout.py --project-root .

Downloads 2023 5-year county estimates from the U.S. Census ACS API and (if
available) adds 2022 CDC/ATSDR SVI theme scores from the project's existing
SVI_2022_US_COUNTY (1).csv. Uses the saved ks_latest/c.pkl, cw.npy, D.npy,
ends.pkl. Never overwrites existing model fits/results. Re-fits only on weeks
strictly before each forecasting origin, with fixed DG--PCS hyperparameters;
compares identical county-week risks and outcomes in weeks 45--91.

Exploratory analyses; do not call a result improvement without checking the
summary and the manuscript-reference baseline audit. ACS variables are static,
not measures of measles susceptibility or causal effects.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

# PRE-SPECIFIED: hyperparameters locked from manuscript development, weeks 0--44.
GAMMA = 1.5
TAU = 3.0
POP_EXPONENT = 0.5
RHO_KM = 100.0
TRAIN_FIRST = 8
HOLD_FIRST = 45
ORIGIN_STEP = 4
# The prior exploratory model_plus.py used 0.5*sum(beta_j^2) as shrinkage.
RIDGE = 0.5
BOOTSTRAPS = 2000
RNG_SEED = 19
API_KEY = None
FOCAL_STATES = ('TX', 'NM', 'KS')

# Each variable uses only information from the 2023 ACS 5-year release.
FEATURE_LABELS = {
    'noncitizen_share': 'Not a US citizen (B05001)',
    'poverty_lt150': 'Income-to-poverty ratio <1.50 (C17002)',
    'no_high_school': 'Age 25+ without high-school diploma (S1501)',
    'age_under18': 'Population younger than 18 years (B01001)',
    'no_medicaid': 'Without Medicaid/means-tested public coverage (C27007)',
    'uninsured': 'Without health insurance (DP03)',
    'below_poverty': 'Below federal poverty threshold (S1701)',
    'bachelors': 'Age 25+ with bachelor degree or higher (S1501)',
    'snap_households': 'Households receiving SNAP (S2201)',
}
SVI_LABELS = {f'svi_theme_{k}': f'2022 CDC SVI Theme {k} (not direct ACS variable)' for k in range(1, 5)}

# Variables confirmed against 2023 Census API group dictionaries.
DETAIL_VARS = (
    ['B05001_001E', 'B05001_006E']
    + [f'C17002_{i:03d}E' for i in range(1, 6)]
    + ['B01001_001E']
    + [f'B01001_{i:03d}E' for i in (3, 4, 5, 6, 27, 28, 29, 30)]
    + ['C27007_001E']
    + [f'C27007_{i:03d}E' for i in (5, 8, 11, 15, 18, 21)]
)
SUBJECT_VARS = (
    'S1701_C03_001E',
    'S1501_C02_007E', 'S1501_C02_008E', 'S1501_C02_015E',
    'S2201_C01_001E', 'S2201_C03_001E',
)
PROFILE_VARS = ('DP03_0099PE',)


def get_json(url: str):
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Measles-ACS-predictor-audit/1.0'})
            with urllib.request.urlopen(req, timeout=45) as response:
                return json.loads(response.read().decode('utf-8'))
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            last = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError('Census ACS API request failed. Census may require a free API key; '
                       'request one at https://api.census.gov/data/key_signup.html '
                       'and set CENSUS_API_KEY or use --api-key. '
                       f'Reason: {last}') from last


def fetch_group(year: int, dataset: str, variables, outdir: Path):
    # Cache underlying API tables to make subsequent runs deterministic.
    cache = outdir / f'acs_{year}_{dataset.replace("/", "_")}_raw.csv'
    if cache.exists():
        frame = pd.read_csv(cache, dtype={'state': str, 'county': str})
        if set(variables).issubset(frame.columns):
            print('  Cached:', cache.name, flush=True)
            return frame
    base = f'https://api.census.gov/data/{year}/acs/acs5'
    if dataset:
        base += '/' + dataset
    query = {'get': ','.join(['NAME'] + list(variables)),
             'for': 'county:*', 'in': 'state:*'}
    if API_KEY:
        query['key'] = API_KEY
    params = urllib.parse.urlencode(query)
    url = f'{base}?{params}'
    print('  Census download:', dataset or 'detailed', flush=True)
    data = get_json(url)
    if not isinstance(data, list) or len(data) < 100:
        raise RuntimeError(f'Unexpected Census response from {url}: {str(data)[:250]}')
    df = pd.DataFrame(data[1:], columns=data[0])
    if df[['state', 'county']].isna().any().any():
        raise RuntimeError('Census returned a county row without state/county FIPS.')
    df.to_csv(cache, index=False)
    return df


def clean_numeric(series):
    s = pd.to_numeric(series, errors='coerce').astype(float)
    # ACS marks unavailable/suppressed numeric estimates with extreme negatives.
    return s.mask(s < -1e6)


def fraction(numerator, denominator):
    numer, denom = np.asarray(numerator, float), np.asarray(denominator, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = numer / np.where(denom > 0, denom, np.nan)
    return np.where((out >= 0) & (out <= 1), out, np.nan)


def load_census_acs(year: int, outdir: Path) -> pd.DataFrame:
    outdir.mkdir(parents=True, exist_ok=True)
    b = fetch_group(year, '', DETAIL_VARS, outdir)
    s = fetch_group(year, 'subject', SUBJECT_VARS, outdir)
    d = fetch_group(year, 'profile', PROFILE_VARS, outdir)
    for df in (b, s, d):
        df['fips'] = df['state'].str.zfill(2) + df['county'].str.zfill(3)
        if df['fips'].duplicated().any():
            raise ValueError('Duplicate FIPS in Census API response.')
    m = b.drop(columns=['NAME', 'state', 'county']).merge(
        s.drop(columns=['NAME', 'state', 'county']), on='fips', validate='one_to_one'
    ).merge(d.drop(columns=['NAME', 'state', 'county']), on='fips', validate='one_to_one')
    for col in set(DETAIL_VARS) | set(SUBJECT_VARS) | set(PROFILE_VARS):
        m[col] = clean_numeric(m[col])
    m['noncitizen_share'] = fraction(m.B05001_006E, m.B05001_001E)
    m['poverty_lt150'] = fraction(sum(m[f'C17002_{i:03d}E'] for i in range(2, 6)),
                                  m.C17002_001E)
    m['no_high_school'] = ((m.S1501_C02_007E + m.S1501_C02_008E) / 100).where(
        lambda x: x.between(0, 1))
    m['age_under18'] = fraction(sum(m[f'B01001_{i:03d}E'] for i in (3, 4, 5, 6, 27, 28, 29, 30)),
                                m.B01001_001E)
    m['no_medicaid'] = fraction(sum(m[f'C27007_{i:03d}E'] for i in (5, 8, 11, 15, 18, 21)),
                                m.C27007_001E)
    m['uninsured'] = (m.DP03_0099PE / 100).where(lambda x: x.between(0, 1))
    m['below_poverty'] = (m.S1701_C03_001E / 100).where(lambda x: x.between(0, 1))
    m['bachelors'] = (m.S1501_C02_015E / 100).where(lambda x: x.between(0, 1))
    m['snap_households'] = fraction(m.S2201_C03_001E, m.S2201_C01_001E)
    cols = ['fips'] + list(FEATURE_LABELS)
    m[cols].to_csv(outdir / f'acs_{year}_county_predictors.csv', index=False)
    return m[cols]


def fips5(s):
    return s.astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(5)


def add_svi(acs, c, project):
    paths = [project / 'SVI_2022_US_COUNTY (1).csv', project / 'SVI_2022_US_COUNTY.csv']
    found = next((p for p in paths if p.exists()), None)
    if found is None:
        print('  2022 SVI CSV not found: SVI themes skipped (they are not direct ACS variables).')
        return acs, {}
    names = [f'RPL_THEME{i}' for i in range(1, 5)]
    frame = pd.read_csv(found, dtype={'FIPS': str}, low_memory=False)
    if not set(['FIPS'] + names).issubset(frame.columns):
        print('  SVI file missing theme columns: SVI themes skipped.')
        return acs, {}
    frame['fips'] = fips5(frame['FIPS'])
    frame = frame.drop_duplicates('fips').set_index('fips')
    for i, col in enumerate(names, 1):
        v = clean_numeric(frame[col]).mask(lambda x: x < 0)
        acs[f'svi_theme_{i}'] = acs['fips'].map(v)
    print('  Loaded 2022 CDC SVI theme percentiles from', found.name)
    return acs, SVI_LABELS


def load_panel(project: Path, tag: str):
    d = project / tag
    files = [d/'c.pkl', d/'cw.npy', d/'D.npy', d/'ends.pkl']
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError('Missing saved panel files:\n' + '\n'.join(missing) +
                                '\nUse the same panel as your manuscript, normally ks_latest.')
    c = pd.read_pickle(d/'c.pkl').reset_index(drop=True)
    cw = np.load(d/'cw.npy')
    D = np.load(d/'D.npy', mmap_mode='r')
    ends = pd.read_pickle(d/'ends.pkl')
    if cw.ndim != 2 or cw.shape[0] != len(c) or D.shape != (len(c), len(c)):
        raise ValueError('Saved panel county ordering/shapes do not match.')
    if cw.shape[1] != len(ends):
        raise ValueError('Saved panel number of weeks and ends.pkl differ.')
    if not {'fips', 'state', 'E_TOTPOP'}.issubset(c.columns):
        raise ValueError('Panel c.pkl must contain fips, state and E_TOTPOP.')
    if (cw < 0).any():
        raise ValueError('Negative case counts in cw.npy.')
    c['fips'] = fips5(c['fips'])
    if c.fips.duplicated().any():
        raise ValueError('County panel contains duplicate FIPS.')
    return c, cw, D, ends


def construct_rows(c, cw, D):
    n, W = cw.shape
    pop = c.E_TOTPOP.to_numpy(dtype=float) / 1e5
    if np.any(pop <= 0):
        raise ValueError('Zero or negative population encountered.')
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(cw, axis=1)], axis=1)
    fw = np.array([np.flatnonzero(cw[i])[0] if np.any(cw[i] > 0) else -1
                   for i in range(n)], dtype=int)
    tt, ii = np.where(~(cum > 0).T)
    keep = tt < W
    tt, ii = tt[keep], ii[keep]
    yy = (fw[ii] == tt).astype(float)
    if not np.array_equal(yy, (cw[ii, tt] > 0).astype(float)):
        # With an already-positive earlier week removed from the risk set, this should hold.
        raise AssertionError('First-report event construction failed.')
    # Locked eight-week temporal weighting.
    R = np.zeros((n, W), dtype=float)
    for delay in range(1, 9):
        if delay < W:
            R[:, delay:] += cw[:, :-delay] * np.exp(-(delay-1)/TAU)
    distance = np.asarray(D, dtype=float)
    K = 1e3 * np.power(distance + 10.0, -GAMMA)
    np.fill_diagonal(K, 0.0)
    dg = K @ R
    pa = np.power(pop, POP_EXPONENT)
    A = pa[:, None] * np.exp(-distance / RHO_KM)
    np.fill_diagonal(A, 0.0)
    denominator = A.sum(axis=0) + pa
    connectivity = A / denominator[None, :]
    pcs = connectivity @ R
    return {
        'tt': tt, 'ii': ii, 'y': yy, 'P': pop[ii], 'lnP': np.log(pop[ii]),
        'S': dg[ii, tt], 'C': pcs[ii, tt],
        'reg': c.state.isin(FOCAL_STATES).to_numpy()[ii],
        'W': W, 'n': n,
    }


def standardize_features(acs, c, outdir):
    data = c[['fips']].merge(acs, on='fips', how='left', validate='one_to_one')
    names = [k for k in list(FEATURE_LABELS) + list(SVI_LABELS) if k in data.columns]
    zcols, audit = [], []
    for name in names:
        arr = data[name].to_numpy(dtype=float)
        missing = ~np.isfinite(arr)
        missing_pct = 100*missing.mean()
        if missing_pct >= 25:
            print(f'WARNING: {name}: {missing_pct:.1f}% counties missing; skipping feature.')
            audit.append(dict(variable=name, missing_count=int(missing.sum()),
                              missing_pct=missing_pct, used=False, note='>=25% missing'))
            continue
        if np.all(missing):
            continue
        fill = np.nanmedian(arr)
        arr = np.array(arr, dtype=float, copy=True)
        arr[missing] = fill
        # Winsorize extreme county percentages before scaling; no outcome information.
        lo, hi = np.percentile(arr, [1, 99])
        arr = np.clip(arr, lo, hi)
        sd = float(arr.std(ddof=0))
        if not np.isfinite(sd) or sd < 1e-8:
            audit.append(dict(variable=name, missing_count=int(missing.sum()),
                              missing_pct=missing_pct, used=False, note='constant'))
            continue
        z = (arr-arr.mean())/sd
        if not np.isfinite(z).all():
            raise ValueError(f'Nonfinite standardized feature: {name}')
        data[name+'_standardized'] = z
        zcols.append(name)
        audit.append(dict(variable=name, missing_count=int(missing.sum()),
                          missing_pct=missing_pct, used=True,
                          note='median imputed, 1st/99th pct winsorized, z-scored'))
    pd.DataFrame(audit).to_csv(outdir/'ACS_feature_missingness.csv', index=False)
    data[['fips'] + [a+'_standardized' for a in zcols]].to_csv(
        outdir/'ACS_model_covariates_standardized.csv', index=False)
    return data, zcols


def model_objective(theta, P, lnP, S, C, X, y, ridge=RIDGE):
    # SAME baseline hazard as DG--PCS; ACS acts as a multiplicative county factor.
    lm, ld, lc, alpha = theta[:4]
    mm, kd, kc = np.exp(theta[:3])
    base_g = (P**alpha) * (mm + kd*S)
    base_c = kc*C
    E = np.exp(np.clip(X @ theta[4:], -20, 20)) if X.shape[1] else 1.0
    lam = (base_g + base_c) * E
    lam = np.maximum(lam, 1e-12)
    positives = y > 0
    # Stable Bernoulli log-likelihood for p=1-exp(-hazard).
    loss = float(np.sum(lam[~positives]) - np.log(-np.expm1(-lam[positives])).sum())
    loss += 0.05*(alpha-1)**2 + ridge*np.sum(theta[4:]**2)
    # d[-log(1-exp(-lambda))]/d lambda = -1/expm1(lambda)
    deriv = np.ones_like(lam)
    deriv[positives] = -1.0/np.expm1(np.minimum(lam[positives], 100.0))
    w = deriv * E
    popalpha = P**alpha
    grad = np.empty(len(theta))
    grad[0] = np.sum(w * popalpha * mm)
    grad[1] = np.sum(w * popalpha * kd * S)
    grad[2] = np.sum(w * kc * C)
    grad[3] = np.sum(w * base_g * lnP) + 0.1*(alpha-1)
    if X.shape[1]:
        grad[4:] = X.T @ (deriv*lam) + 2*ridge*theta[4:]
    return loss, grad


def fit_one(rows, F, Xcounty, included, start=None):
    ii = F['ii'][rows]
    X = Xcounty[ii][:, included] if included else np.zeros((len(rows), 0))
    bounds = [(-16, 0), (-16, 4), (-16, 4), (0, 2)] + [(-1.5, 1.5)]*len(included)
    x0 = (np.array([-9., -5., -5., 0.6] + [0.]*len(included))
          if start is None else np.asarray(start, dtype=float))
    r = minimize(model_objective, x0,
                 args=(F['P'][rows], F['lnP'][rows], F['S'][rows], F['C'][rows], X,
                       F['y'][rows]),
                 method='L-BFGS-B', jac=True, bounds=bounds,
                 options={'maxiter': 200, 'ftol': 1e-9})
    if not r.success:
        print('  Optimization note:', r.message)
    return r.x


def predict(theta, F, Xcounty, included, rows):
    lm, ld, lc, alpha = theta[:4]
    if included:
        linear = Xcounty[F['ii'][rows]][:, included] @ theta[4:]
        mult = np.exp(np.clip(linear, -20, 20))
    else:
        mult = 1.
    hazard = (F['P'][rows]**alpha * (np.exp(lm) + np.exp(ld)*F['S'][rows])
              + np.exp(lc)*F['C'][rows])*mult
    return -np.expm1(-np.maximum(hazard, 0))


def rolling_fit(F, Xcounty, included, name):
    tt, y = F['tt'], F['y']
    raw = np.full(len(tt), np.nan)
    th = None
    for t0 in range(TRAIN_FIRST, F['W'], ORIGIN_STEP):
        train = np.flatnonzero(tt < t0)
        test = np.flatnonzero((tt >= t0) & (tt < min(t0+ORIGIN_STEP, F['W'])))
        if len(train) == 0 or len(test) == 0:
            continue
        th = fit_one(train, F, Xcounty, included, start=th)
        raw[test] = predict(th, F, Xcounty, included, test)
    print(f'  {name}: complete ({int(np.isfinite(raw).sum()):,} scored county-weeks)', flush=True)
    return raw


def historical_recalibrate(F, raw):
    # Replicate model.py: separate focal/nonfocal cumulative past-event scaling.
    cal = np.full_like(raw, np.nan)
    tt, y, reg = F['tt'], F['y'], F['reg']
    h = -np.log1p(-np.clip(raw, 0, 1-1e-12))
    for focal in (True, False):
        mask = (reg == focal) & np.isfinite(raw)
        for t0 in range(TRAIN_FIRST, F['W'], ORIGIN_STEP):
            block = mask & (tt >= t0) & (tt < t0+ORIGIN_STEP)
            past = mask & (tt < t0)
            scale = 1.
            if t0-TRAIN_FIRST >= 12 and past.sum() and raw[past].sum() > 0:
                scale = y[past].sum() / raw[past].sum()
            cal[block] = -np.expm1(-scale*h[block])
    return cal


def weekly_hits(F, probs, first=HOLD_FIRST):
    eligible = (F['tt'] >= first) & np.isfinite(probs)
    weeks = np.unique(F['tt'][eligible])
    out = []
    # Seeded tie-breakers match model.py's rng=default_rng(1) over all risk rows.
    ties = np.random.default_rng(1).random(len(F['tt']))
    for w in weeks:
        idx = np.flatnonzero(eligible & (F['tt'] == w))
        order = np.lexsort((ties[idx], -probs[idx]))
        yy = F['y'][idx][order]
        h10 = int(yy[:max(1, int(np.ceil(.10*len(idx))))].sum())
        h25 = int(yy[:max(1, int(np.ceil(.25*len(idx))))].sum())
        out.append((int(w), len(idx), int(yy.sum()), h10, h25))
    return np.asarray(out, dtype=int)


def get_metrics(F, p, ws):
    mask = (F['tt'] >= HOLD_FIRST) & np.isfinite(p)
    events = int(ws[:, 2].sum())
    if events == 0:
        raise ValueError('No first reports in the forward holdout.')
    return dict(events=events, top10_hits=int(ws[:, 3].sum()),
                top25_hits=int(ws[:, 4].sum()), top10_pct=100*ws[:, 3].sum()/events,
                top25_pct=100*ws[:, 4].sum()/events,
                AUC=float(roc_auc_score(F['y'][mask], p[mask])),
                predicted_over_observed=float(np.nansum(p[mask])/events))


def bootstrap_paired_difference(baseline_ws, model_ws):
    if not np.array_equal(baseline_ws[:, 0], model_ws[:, 0]):
        raise ValueError('Different holdout weeks between models.')
    if not np.array_equal(baseline_ws[:, 2], model_ws[:, 2]):
        raise ValueError('Different observed events between models.')
    n = len(baseline_ws)
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.integers(0, n, size=(BOOTSTRAPS, n))
    e = baseline_ws[idx, 2].sum(axis=1)
    ok = e > 0
    d10 = 100 * (model_ws[idx, 3].sum(1)[ok]-baseline_ws[idx, 3].sum(1)[ok])/e[ok]
    d25 = 100 * (model_ws[idx, 4].sum(1)[ok]-baseline_ws[idx, 4].sum(1)[ok])/e[ok]
    return tuple(np.percentile(z, [2.5, 97.5]) for z in (d10, d25))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root', default='.', help='MeaslesUS project directory')
    ap.add_argument('--tag', default='ks_latest', help='Saved county panel directory')
    ap.add_argument('--acs-year', type=int, default=2023,
                    help='2023 recommended. Later releases require explicit release-date audit.')
    ap.add_argument('--no-svi', action='store_true', help='Ignore locally available 2022 SVI themes')
    ap.add_argument('--api-key', default=None, help='Optional Census API key; also reads CENSUS_API_KEY environment variable')
    args = ap.parse_args()
    global API_KEY
    API_KEY = args.api_key or os.environ.get('CENSUS_API_KEY')
    if args.acs_year > 2023:
        raise ValueError('Do not use ACS releases later than 2023 for 2025 forecasting without '
                         'auditing exactly when the data were publicly available.')
    root = Path(args.project_root).resolve()
    outdir = root/'acs_dgpcs_audit'
    outdir.mkdir(parents=True, exist_ok=True)
    print('Project:', root)
    print('Panel:', args.tag)
    print(f'ACS: {args.acs_year} five-year estimates (fixed, pre-outbreak)', flush=True)
    if not API_KEY:
        print('Census API key not set. If Census rejects the request, obtain a free key: '
              'https://api.census.gov/data/key_signup.html', flush=True)
    c, cw, D, ends = load_panel(root, args.tag)
    if cw.shape[1] <= HOLD_FIRST:
        raise ValueError('Panel does not include weeks 45 onwards.')
    print('Panel shape:', len(c), 'counties;', cw.shape[1], 'weeks')
    acs = load_census_acs(args.acs_year, outdir)
    if not args.no_svi:
        acs, _ = add_svi(acs, c, root)
    data, names = standardize_features(acs, c, outdir)
    if not names:
        raise ValueError('No usable ACS predictors after joining counties.')
    print('Predictors:', ', '.join(names), flush=True)
    Xcounty = data[[n+'_standardized' for n in names]].to_numpy(float)
    if not np.isfinite(Xcounty).all():
        raise ValueError('Nonfinite ACS features after imputation/scaling.')
    F = construct_rows(c, cw, D)
    print('Holdout weeks:', HOLD_FIRST, 'to', F['W']-1,
          'observed first reports:', int(F['y'][F['tt']>=HOLD_FIRST].sum()), flush=True)
    designs = [('DG--PCS reference (no added ACS)', [])]
    for i, name in enumerate(names):
        designs.append((name, [i]))
    # Test an ACS-only joint extension separately from a joint SVI extension.
    acs_idx = [i for i, name in enumerate(names) if name in FEATURE_LABELS]
    svi_idx = [i for i, name in enumerate(names) if name in SVI_LABELS]
    if len(acs_idx) > 1:
        designs.append(('ALL ACS variables jointly', acs_idx))
    if len(svi_idx) > 1:
        designs.append(('ALL four SVI themes jointly', svi_idx))
        designs.append(('ALL ACS + SVI jointly', list(range(len(names)))))
    print('Models to fit:', len(designs), '(baseline + individual and joint extensions)', flush=True)
    results = []
    week_tables = {}
    base_ws = base_metrics = None
    for k, (name, indices) in enumerate(designs, 1):
        print(f'[{k}/{len(designs)}] Fitting {name}', flush=True)
        raw = rolling_fit(F, Xcounty, indices, name)
        cal = historical_recalibrate(F, raw)
        raw_w = weekly_hits(F, raw)
        cal_w = weekly_hits(F, cal)
        week_tables[name] = cal_w
        for label, prob, ws in (('raw', raw, raw_w), ('calibrated', cal, cal_w)):
            vals = get_metrics(F, prob, ws)
            results.append(dict(model=name, prediction=label, predictors=','.join(names[i] for i in indices),
                                n_added=len(indices), **vals))
        if base_ws is None:
            base_ws, base_metrics = cal_w, get_metrics(F, cal, cal_w)
        else:
            if not np.array_equal(cal_w[:, 2], base_ws[:, 2]):
                raise AssertionError('Model comparisons use different events.')
        # Intermediate checkpoint so completed analyses are saved even if interrupted.
        pd.DataFrame(results).to_csv(outdir/'DGPCS_ACS_all_model_results.csv', index=False)
    df = pd.DataFrame(results)
    b = df[(df.model == designs[0][0]) & (df.prediction == 'calibrated')].iloc[0]
    for setting in ('raw', 'calibrated'):
        ix = df.prediction == setting
        row = df[ix & (df.model == designs[0][0])].iloc[0]
        for col in ('top10_pct', 'top25_pct', 'AUC', 'predicted_over_observed'):
            df.loc[ix, 'delta_'+col] = df.loc[ix, col] - row[col]
    # Paired confidence intervals use whole weeks, preserving each week's events.
    for name, _ in designs[1:]:
        (ci10, ci25) = bootstrap_paired_difference(base_ws, week_tables[name])
        ix = (df.model == name) & (df.prediction == 'calibrated')
        df.loc[ix, 'delta_top10_95ci_low_pp'] = ci10[0]
        df.loc[ix, 'delta_top10_95ci_high_pp'] = ci10[1]
        df.loc[ix, 'delta_top25_95ci_low_pp'] = ci25[0]
        df.loc[ix, 'delta_top25_95ci_high_pp'] = ci25[1]
    df.to_csv(outdir/'DGPCS_ACS_all_model_results.csv', index=False)
    weekly_dump = []
    for name, ws in week_tables.items():
        for week, nrisk, nevent, h10, h25 in ws:
            weekly_dump.append(dict(model=name, week=int(week),
                                    date=str(pd.Timestamp(ends[int(week)]).date()),
                                    n_at_risk=int(nrisk), n_events=int(nevent),
                                    top10_hits=int(h10), top25_hits=int(h25)))
    pd.DataFrame(weekly_dump).to_csv(outdir/'ACS_weekly_audit.csv', index=False)
    sel = df[df.prediction == 'calibrated'].copy()
    print('\n=== NATIONAL HOLDOUT RESULTS (historically recalibrated) ===')
    print(sel[['model','events','top10_hits','top25_hits','top10_pct','top25_pct',
               'AUC','delta_top10_pct','delta_top25_pct']].round(3).to_string(index=False))
    ref_ok = (int(b.events) == 190 and int(b.top10_hits) == 98 and int(b.top25_hits) == 148)
    print('\nManuscript comparison check:',
          'PASS (190 events; 98 top-10; 148 top-25)' if ref_ok else 'NOT MATCHED')
    if not ref_ok:
        print('IMPORTANT: Current baseline does not reproduce the manuscript counts. '
              'Do NOT report these as directly matching your published benchmark '
              'until the panel, hazard treatment, and calibration are reconciled.')
    explain = [
        'ACS 2023 5-year estimates are fixed throughout the 2025-2026 forecasts.',
        'Baseline uses DG--PCS locked parameters gamma=1.5, tau=3, a=0.5, rho=100km.',
        'Added predictors multiplicatively scale the full county hazard.',
        'Each model re-fits every 4 weeks on preceding outcome weeks only; same risk sets.',
        f'Added ACS coefficients use an L2 penalty ({RIDGE} times sum beta^2).',
        'Covariates median-imputed and z-scored using pre-period static county data.',
        'Primary comparisons use top-10%, top-25% event capture and pooled county-week AUC.',
        'Paired 95% percentile intervals resample entire prediction weeks (2000 replicates).',
        'The joint nine-feature extension can be correlated/unstable; results are exploratory.',
        'Multiple variables were tested: bootstrap intervals are not multiplicity adjusted.',
        'Model selection by inspecting the holdout is exploratory, not an independent test.',
        '2022 CDC SVI themes, if available, are from CDC/ATSDR and not directly from ACS API.',
        f'Baseline manuscript audit passed: {ref_ok}.',
    ]
    (outdir/'READ_ME_AND_REPORTING_NOTES.txt').write_text('\n'.join(explain)+'\n', encoding='utf-8')
    print('Saved files in:', outdir)
    print('Do NOT claim ACS improved prediction until actual comparisons have run and been checked.')

if __name__ == '__main__':
    main()
