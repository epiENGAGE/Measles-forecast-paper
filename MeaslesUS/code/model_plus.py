import pandas as pd
import numpy as np
import warnings
import time
import sys
import os
from pathlib import Path

warnings.filterwarnings('ignore')

from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score

# Project root = folder above /code
HERE = str(Path(__file__).resolve().parents[1]) + os.sep

# Keep the settings from the current model
FOCAL = ['TX', 'NM', 'KS']
TS = 8
HOLD = 45
STEP = 4

# Put these two supplied files in the MeaslesUS project root.
MOBILITY_FILE = Path(HERE) / 'county_od_2024-10-07.csv.gz'
SVI_FILE = Path(HERE) / 'SVI_2022_US_COUNTY (1).csv'

# V0-V3b are unchanged conceptually.
# V4 = V3b + observed mobility gravity.
# V5 = V4 + all four SVI themes jointly.
VAR = {
    'V0':  dict(k1=0, k2=0, km=0, sus=0, svi=0),
    'V1':  dict(k1=1, k2=0, km=0, sus=0, svi=0),
    'V2':  dict(k1=1, k2=1, km=0, sus=0, svi=0),
    'V3':  dict(k1=1, k2=1, km=0, sus=2, svi=0),
    'V3b': dict(k1=1, k2=1, km=0, sus=1, svi=0),
    'V4':  dict(k1=1, k2=1, km=1, sus=1, svi=0),
    'V5':  dict(k1=1, k2=1, km=1, sus=1, svi=1),
}

LABEL = {
    'V0': 'Population only',
    'V1': '+ recent-case gravity',
    'V2': '+ care-seeking flow',
    'V3': '+ non-citizen share',
    'V3b': '+ non-citizen & Anabaptist',
    'V4': '+ mobility gravity',
    'V5': '+ four SVI themes',
}

SVI_COLS = ['RPL_THEME1', 'RPL_THEME2', 'RPL_THEME3', 'RPL_THEME4']
MOB_EXPONENTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def _fips(x):
    """Return zero-padded 5-digit county FIPS strings."""
    return (
        pd.Series(x)
        .astype(str)
        .str.replace(r'\\.0$', '', regex=True)
        .str.zfill(5)
        .values
    )


class Panel:
    def __init__(s, tag):
        d = HERE + tag + '/'
        s.c = pd.read_pickle(d + 'c.pkl')
        s.cw = np.load(d + 'cw.npy')
        s.D = np.load(d + 'D.npy').astype(float)
        s.ends = pd.read_pickle(d + 'ends.pkl')

        s.n, s.W = s.cw.shape
        c = s.c
        s.pop = c.E_TOTPOP.values.astype(float) / 1e5
        s.cum = np.concatenate([np.zeros((s.n, 1)), np.cumsum(s.cw, 1)], 1)
        s.ever = s.cum > 0
        s.fw = np.array([
            np.nonzero(s.cw[i])[0][0] if s.cw[i].sum() > 0 else -1
            for i in range(s.n)
        ])
        s.tt, s.ii = np.where(~s.ever.T)
        s.y = (s.fw[s.ii] == s.tt).astype(float)
        s.lab = s.tt < s.W
        s.reg = c.state.isin(FOCAL).values[s.ii]
        s.P = s.pop[s.ii]
        s.xnc = (c.nc.values / 10.0)[s.ii]
        s.xpl = (c.plain.values / 100.0)[s.ii]

        s._load_svi()
        s._load_mobility()
        s._feats()

    def _load_svi(s):
        if not SVI_FILE.exists():
            raise FileNotFoundError(
                f'Missing SVI file: {SVI_FILE}\\n'
                'Copy SVI_2022_US_COUNTY (1).csv into the MeaslesUS project root.'
            )

        sv = pd.read_csv(SVI_FILE, usecols=['FIPS'] + SVI_COLS)
        sv['fips'] = _fips(sv['FIPS'])

        # 2022 SVI is fixed before the outbreak. Standardize against the national
        # county distribution; this does not use measles outcomes.
        for col in SVI_COLS:
            sv[col] = pd.to_numeric(sv[col], errors='coerce')
        mu = sv[SVI_COLS].mean()
        sd = sv[SVI_COLS].std(ddof=0).replace(0, 1)
        sv[SVI_COLS] = (sv[SVI_COLS] - mu) / sd

        cfips = _fips(s.c['fips'])
        z = sv.set_index('fips')[SVI_COLS].reindex(cfips)
        missing = int(z.isna().any(axis=1).sum())
        if missing:
            # Only a fallback. With the supplied 2022 SVI county file this should
            # normally be zero for model counties.
            z = z.fillna(0.0)
            print(f'SVI: {missing} model counties missing; filled with national mean (z=0).', flush=True)

        s.svi_county = z.to_numpy(dtype=float)
        s.Xsvi = s.svi_county[s.ii]

    def _load_mobility(s):
        if not MOBILITY_FILE.exists():
            raise FileNotFoundError(
                f'Missing mobility file: {MOBILITY_FILE}\\n'
                'Copy county_od_2024-10-07.csv.gz into the MeaslesUS project root.'
            )

        mob = pd.read_csv(
            MOBILITY_FILE,
            usecols=['origin_county', 'destination_county', 'estimated_weekly_visits'],
            dtype={'origin_county': str, 'destination_county': str}
        )
        mob['origin'] = _fips(mob['origin_county'])
        mob['dest'] = _fips(mob['destination_county'])
        mob['flow'] = pd.to_numeric(mob['estimated_weekly_visits'], errors='coerce').fillna(0.0)
        mob = mob[(mob['origin'] != mob['dest']) & (mob['flow'] > 0)].copy()

        cfips = _fips(s.c['fips'])
        idx = {f: i for i, f in enumerate(cfips)}
        oi = mob['origin'].map(idx)
        dj = mob['dest'].map(idx)
        keep = oi.notna() & dj.notna()

        rows = oi[keep].astype(int).to_numpy()
        cols = dj[keep].astype(int).to_numpy()
        vals = mob.loc[keep, 'flow'].to_numpy(dtype=float)

        # Rows are origin/at-risk county i; columns are destination/source county j.
        # Thus W @ R gives exposure of county i to recent cases in counties j that
        # people from i visit. Self-county mobility is explicitly excluded above.
        s.mob_base = csr_matrix((vals, (rows, cols)), shape=(s.n, s.n))
        s.mob_base.sum_duplicates()
        s.mob_base.setdiag(0)
        s.mob_base.eliminate_zeros()

        covered = np.unique(np.r_[rows, cols]).size
        print(
            f'mobility network: {s.mob_base.nnz:,} cross-county OD links; '
            f'{covered:,}/{s.n:,} model counties represented',
            flush=True
        )

    def _feats(s):
        n, W, D = s.n, s.W, s.D

        def decayed(tau, L=8):
            R = np.zeros((n, W + 1))
            for t in range(W + 1):
                for k in range(1, L + 1):
                    if t - k >= 0:
                        R[:, t] += s.cw[:, t-k] * np.exp(-(k-1) / tau)
            return R

        s.Rs = {tau: decayed(tau) for tau in (1.5, 3.0)}
        s.Sg = {}
        s.Cs = {}
        s.Mg = {}
        s.nat = {}

        # Existing distance gravity -- unchanged.
        for g in (1.5, 2.2, 3.0):
            K = (D + 10.0) ** (-g) * 1e3
            np.fill_diagonal(K, 0.0)
            for tau, R in s.Rs.items():
                s.Sg[(g, tau)] = (K @ R).astype(np.float32)

        # Existing synthetic care-seeking flow -- unchanged.
        for a in (0.5, 1.0):
            pa = s.pop ** a
            for rho in (50.0, 100.0, 200.0):
                A = pa[:, None] * np.exp(-D / rho)
                np.fill_diagonal(A, 0.0)
                den = A.sum(0) + pa
                Pm = A / den[None, :]
                for tau, R in s.Rs.items():
                    s.Cs[(a, rho, tau)] = (Pm @ R).astype(np.float32)

        # NEW: empirical mobility gravity using origin-normalized connectivity.
        # q_ij = trips_ij / sum_{k != i} trips_ik, so each origin county's
        # cross-county mobility weights sum to 1 before applying beta. This keeps
        # absolute county trip volume (and therefore county size) from entering
        # the mobility term a second time; population is already modeled separately.
        row_totals = np.asarray(s.mob_base.sum(axis=1)).ravel().astype(float)
        inv = np.zeros_like(row_totals)
        ok = row_totals > 0
        inv[ok] = 1.0 / row_totals[ok]
        Qmob = s.mob_base.multiply(inv[:, None]).tocsr()

        for beta in MOB_EXPONENTS:
            Wmob = Qmob.copy().astype(float)
            Wmob.data = Wmob.data ** beta
            med = np.median(Wmob.data) if Wmob.data.size else 1.0
            if not np.isfinite(med) or med <= 0:
                med = 1.0
            # Purely numerical rescaling; a constant multiplier is absorbed by
            # the fitted mobility coefficient and does not alter OD rankings.
            Wmob.data /= med
            for tau, R in s.Rs.items():
                s.Mg[(beta, tau)] = (Wmob @ R).astype(np.float32)

        for tau, R in s.Rs.items():
            s.nat[tau] = np.log1p(R.sum(0))

        # Existing benchmark feature -- unchanged.
        d1 = np.full(len(s.tt), 3000.0)
        for t in range(1, W + 1):
            k = np.where(s.tt == t)[0]
            rec = np.where(s.cum[:, t] - s.cum[:, max(0, t-3)] > 0)[0]
            if len(rec):
                Dr = D[np.ix_(s.ii[k], rec)].copy()
                Dr[Dr == 0] = np.inf
                d1[k] = Dr.min(1)
        s.d1 = d1
        s.rnd = np.random.default_rng(1).random(len(s.tt))

    def build(s, g, tau, a, rho, beta=None):
        S = s.Sg[(g, tau)][s.ii, s.tt].astype(float)
        C = (
            s.Cs[(a, rho, tau)][s.ii, s.tt].astype(float)
            if a is not None else np.zeros(len(s.tt))
        )
        Gm = (
            s.Mg[(beta, tau)][s.ii, s.tt].astype(float)
            if beta is not None else np.zeros(len(s.tt))
        )
        return S, C, Gm, s.nat[tau][s.tt]


def lam(th, S, C, Gm, P, xnc, xpl, Xsvi):
    lm, lk1, lk2, lkm, al, dn, dp, b1, b2, b3, b4 = th
    social = dn*xnc + dp*xpl + Xsvi @ np.array([b1, b2, b3, b4])
    return (
        np.exp(social)
        * P**al
        * (np.exp(lm) + np.exp(lk1)*S + np.exp(lkm)*Gm)
        + np.exp(lk2)*C
    )


def nll(th, M, rows, S, C, Gm):
    l = lam(
        th,
        S[rows], C[rows], Gm[rows], M.P[rows],
        M.xnc[rows], M.xpl[rows], M.Xsvi[rows]
    )
    p = np.clip(1 - np.exp(-l), 1e-12, 1-1e-9)
    yy = M.y[rows]
    ridge = 0.5 * np.sum(np.asarray(th[5:])**2)
    return (
        -(yy*np.log(p) + (1-yy)*np.log1p(-p)).sum()
        + ridge
        + 0.05*(th[4]-1)**2
    )


def fit(M, rows, S, C, Gm, v, x0=None):
    # [lm, lk1, lk2, lkm, alpha_pop, d_nc, d_plain, svi1, svi2, svi3, svi4]
    b = [
        (-16, 0), (-16, 4), (-16, 4), (-16, 4), (0, 2),
        (-1, 1), (-1, 1),
        (-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5)
    ]
    if not v['k1']:
        b[1] = (-16, -16)
    if not v['k2']:
        b[2] = (-16, -16)
    if not v['km']:
        b[3] = (-16, -16)
    if v['sus'] == 0:
        b[5] = (0, 0)
        b[6] = (0, 0)
    if v['sus'] == 2:
        b[6] = (0, 0)
    if not v['svi']:
        for j in range(7, 11):
            b[j] = (0, 0)

    if x0 is None:
        x0 = np.array([-9, -5, -5, -5, 0.6, 0, 0, 0, 0, 0, 0.0])
    else:
        x0 = np.asarray(x0, dtype=float)
    x0 = np.clip(x0, [a for a, _ in b], [bb for _, bb in b])

    r = minimize(
        nll, x0, args=(M, rows, S, C, Gm),
        method='L-BFGS-B', bounds=b
    )
    return r.x, r.fun


def tune(M, log=print, mask=None):
    trn = (
        np.where(M.lab & (M.tt < HOLD))[0]
        if mask is None else np.where(M.lab & mask)[0]
    )
    best = {}

    # Existing V0-V2 tuning -- unchanged.
    for vn in ('V0', 'V1', 'V2'):
        v = VAR[vn]
        res = []
        if vn == 'V0':
            combos = [(1.5, 1.5, None, None)]
        elif vn == 'V1':
            combos = [
                (g, t, None, None)
                for g in (1.5, 2.2, 3.0)
                for t in (1.5, 3.0)
            ]
        else:
            combos = [
                (g, t, a, r)
                for g in (1.5, 2.2, 3.0)
                for t in (1.5, 3.0)
                for a in (0.5, 1.0)
                for r in (50.0, 100.0, 200.0)
            ]
        for h in combos:
            S, C, Gm, N = M.build(*h)
            th, f = fit(M, trn, S, C, Gm, v)
            res.append((f, h, th))
        f, h, th = min(res, key=lambda z: z[0])
        best[vn] = (h, th)
        log(f'tuned {vn}: hyper(gamma,tau,a,rho)={h} trainNLL={f:.1f}')

    # Existing susceptibility models retain the V2 dynamic hyperparameters.
    best['V3'] = (best['V2'][0], best['V2'][1])
    best['V3b'] = (best['V2'][0], best['V2'][1])

    # NEW: add mobility gravity on top of the current richest V3b specification.
    # Keep V2's existing gamma/tau/a/rho fixed and tune only the mobility-flow
    # exponent using the same training period.
    base_h = best['V2'][0]
    res = []
    for beta in MOB_EXPONENTS:
        h = tuple(base_h) + (beta,)
        S, C, Gm, N = M.build(*h)
        th, f = fit(M, trn, S, C, Gm, VAR['V4'])
        res.append((f, h, th))
    f, h, th = min(res, key=lambda z: z[0])
    best['V4'] = (h, th)
    log(f'tuned V4: hyper(gamma,tau,a,rho,mob_beta)={h} trainNLL={f:.1f}')

    # V5 tests the four SVI themes without re-optimizing connectivity hyperparams.
    best['V5'] = (best['V4'][0], best['V4'][1])
    return best


def rolling(M, best, scope):
    """Rolling-origin fits. Existing logic is unchanged; V4/V5 are extra variants."""
    out = {}
    for vn, v in VAR.items():
        h, th0 = best[vn]
        S, C, Gm, N = M.build(*h)
        p = np.full(len(M.tt), np.nan)
        th = th0
        for t0 in range(TS, M.W, STEP):
            trm = {
                'pooled': np.ones(len(M.tt), bool),
                'focal': M.reg,
                'oor': ~M.reg
            }[scope]
            prm = {
                'pooled': np.ones(len(M.tt), bool),
                'focal': M.reg,
                'oor': M.reg
            }[scope]
            rows = np.where(M.lab & (M.tt < t0) & trm)[0]
            te = np.where(
                (M.tt >= t0) &
                (M.tt < min(t0 + STEP, M.W)) &
                prm
            )[0]
            th, _ = fit(M, rows, S, C, Gm, v, x0=th)
            p[te] = 1 - np.exp(-lam(
                th, S[te], C[te], Gm[te], M.P[te],
                M.xnc[te], M.xpl[te], M.Xsvi[te]
            ))
        out[vn] = p
    return out


def calibrate(M, p):
    """Existing rolling multiplicative hazard recalibration."""
    q = np.full_like(p, np.nan)
    for grp in (True, False):
        gm = (M.reg == grp) & np.isfinite(p)
        if gm.sum() == 0:
            continue
        lam_ = -np.log1p(-np.clip(p, 0, 1-1e-12))
        for t0 in range(TS, M.W, STEP):
            blk = gm & (M.tt >= t0) & (M.tt < t0 + STEP)
            past = gm & (M.tt < t0) & M.lab
            scale = 1.0
            if (t0-TS) >= 12 and past.sum() > 0 and p[past].sum() > 0:
                scale = M.y[past].sum() / p[past].sum()
            q[blk] = 1 - np.exp(-scale * lam_[blk])
    return q


rng_cache = {}


def weekstats(M, score, mask, fr=(0.10, 0.25)):
    m = mask & np.isfinite(score)
    rows = []
    for w in np.unique(M.tt[m]):
        k = np.where(m & (M.tt == w))[0]
        sc = score[k]
        yy = M.y[k]
        o = np.lexsort((M.rnd[k], -sc))
        r = [w, len(k), yy.sum()]
        for f in fr:
            r.append(yy[o[:max(1, int(np.ceil(f*len(k))))]].sum())
        rows.append(r)
    return np.array(rows)


def boot_cap(ws, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(ws)
    idx = rng.integers(0, n, (B, n))
    ev = ws[idx, 2].sum(1)
    h10 = ws[idx, 3].sum(1) / ev
    h25 = ws[idx, 4].sum(1) / ev
    return h10, h25


def benchmarks(M):
    pop = M.P.copy()
    near = -M.d1
    within = np.where(M.d1 < 150, M.P, 0.0) + 1e-9*M.P*0
    return {
        'B1 population rank': pop,
        'B2 nearest recent case (distance)': near,
        'B3 population among counties within 150 km of a recent case': within
    }
