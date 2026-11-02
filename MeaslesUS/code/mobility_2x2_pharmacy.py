"""
Correct 2x2 mobility experiment for the MeaslesUS county first-case model.

This script implements exactly the four cells agreed with the user/boss:

    DG+PCS : boss distance-based gravity + boss synthetic population/distance care-seeking
    MG+PCS : normalized general-mobility gravity + boss synthetic population/distance care-seeking
    DG+MCS : boss distance-based gravity + empirical pharmacy OD care-seeking
    MG+MCS : normalized general-mobility gravity + empirical pharmacy OD care-seeking

Non-citizen, Anabaptist and SVI terms are deliberately excluded.

INPUTS expected in the MeaslesUS project root
---------------------------------------------
1) county_od_2024-10-07.csv.gz
   columns: origin_county, destination_county, estimated_weekly_visits
   Used ONLY for MG (general-mobility gravity).

2) county_to_county_pharmacy_counts.csv
   columns: origin_county, dest_county, visitor_count
   Used ONLY for MCS (empirical pharmacy care-seeking).

3) <tag>/c.pkl, cw.npy, D.npy, ends.pkl
   The same panel files used by the boss model.

FUNCTIONAL FORMS
----------------
Recent cases R_jt are the boss model's 8-week exponentially decayed case series.

DG_it = 1e3 * sum_{j != i} (d_ij + 10)^(-gamma) R_jt

MG_it = sum_{j != i} q_ij^beta R_jt
where q_ij = general trips i->j / all CROSS-COUNTY general trips leaving i.
The denominator is computed from the full national OD file BEFORE restricting
links to counties in the analytic panel. This matches the stated q_ij formula
and avoids renormalizing away travel to excluded counties.

PCS_it = sum_{j != i} pi_{j->i} R_jt
where pi is the boss Huff-style population/distance care-seeking probability.
This is copied from the original V2 formulation.

MCS_it = sum_{j != i} m_{j->i} R_jt
where m_{j->i} = pharmacy visitors j->i / all pharmacy visitors leaving j.
The denominator includes j->j pharmacy use. The j->j flow itself contributes
zero to first-case exposure, so local care acts as a stay-local probability.
The denominator is computed from the full pharmacy OD file before panel
subsetting, so trips to destinations outside the analytic panel are not silently
redistributed to model counties.

All four cells use the same hazard placement as boss V2:

lambda_it = P_i^alpha * (mu + kappa_G * gravity_it) + kappa_C * care_it

where gravity is DG or MG and care is PCS or MCS.

FACTORIAL HYPERPARAMETER LOCKING
--------------------------------
To make the contrasts genuinely interpretable as DG vs MG and PCS vs MCS:

A) DG+PCS is tuned exactly like boss V2 on the relevant training data.
   This selects gamma, tau, care_a and care_rho.
B) Those selected tau/care_a/care_rho values are LOCKED for MG+PCS; only
   mob_beta is selected on the same training data.
C) The same selected gamma/tau define DG in DG+MCS.
D) The same selected mob_beta/tau define MG in MG+MCS.

Thus PCS settings do not change just because DG is replaced by MG, and DG/MG
settings do not change just because PCS is replaced by MCS.

For the static TX/NM/KS spatial holdout, this locking procedure is repeated
using only the other states, matching the boss design in which structural
hyperparameters are re-selected without focal-state information.

Usage in Spyder from the MeaslesUS project root:
    %run code/mobility_2x2_pharmacy.py ks_latest

Outputs (new names, so the earlier invalid proxy-MCS run is NOT overwritten):
    <tag>/results_2x2_pharmacy.pkl
    <tag>/mobility_2x2_pharmacy_table.csv
    <tag>/mobility_2x2_pharmacy_paired.csv
    <tag>/mobility_2x2_pharmacy_hyperparameters.csv
    <tag>/mobility_2x2_pharmacy_metadata.txt
"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')

HERE = str(Path(__file__).resolve().parents[1]) + os.sep
FOCAL = ['TX', 'NM', 'KS']
TS = 8
HOLD = 45
STEP = 4

GENERAL_MOBILITY_FILE = Path(HERE) / 'county_od_2024-10-07.csv.gz'
PHARMACY_OD_FILE = Path(HERE) / 'county_to_county_pharmacy_counts.csv'

MOB_EXPONENTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
TAUS = (1.5, 3.0)
GAMMAS = (1.5, 2.2, 3.0)
CARE_A = (0.5, 1.0)
CARE_RHO = (50.0, 100.0, 200.0)

MODELS = ('DG+PCS', 'MG+PCS', 'DG+MCS', 'MG+MCS')


def _fips_series(x):
    return (
        pd.Series(x)
        .astype(str)
        .str.replace(r'\.0$', '', regex=True)
        .str.zfill(5)
    )


def _safe_origin_denominator(origin_fips, totals):
    """Map a full-file origin-total Series onto model counties."""
    arr = np.array([float(totals.get(f, 0.0)) for f in origin_fips], dtype=float)
    inv = np.zeros_like(arr)
    ok = arr > 0
    inv[ok] = 1.0 / arr[ok]
    return arr, inv


class Panel:
    def __init__(self, tag):
        d = Path(HERE) / tag
        self.c = pd.read_pickle(d / 'c.pkl')
        self.cw = np.load(d / 'cw.npy')
        self.D = np.load(d / 'D.npy').astype(float)
        self.ends = pd.read_pickle(d / 'ends.pkl')

        self.n, self.W = self.cw.shape
        self.pop = self.c.E_TOTPOP.values.astype(float) / 1e5
        self.cfips = _fips_series(self.c['fips']).to_numpy()
        self.fips_to_idx = {f: i for i, f in enumerate(self.cfips)}

        self.cum = np.concatenate(
            [np.zeros((self.n, 1)), np.cumsum(self.cw, axis=1)], axis=1
        )
        self.ever = self.cum > 0
        self.fw = np.array([
            np.nonzero(self.cw[i])[0][0] if self.cw[i].sum() > 0 else -1
            for i in range(self.n)
        ])
        self.tt, self.ii = np.where(~self.ever.T)
        self.y = (self.fw[self.ii] == self.tt).astype(float)
        self.lab = self.tt < self.W
        self.reg = self.c.state.isin(FOCAL).values[self.ii]
        self.P = self.pop[self.ii]
        self.rnd = np.random.default_rng(1).random(len(self.tt))

        self._load_general_mobility()
        self._load_pharmacy_od()
        self._features()

    def _load_general_mobility(self):
        if not GENERAL_MOBILITY_FILE.exists():
            raise FileNotFoundError(
                f'Missing general mobility file: {GENERAL_MOBILITY_FILE}\n'
                'Put county_od_2024-10-07.csv.gz in the MeaslesUS project root.'
            )

        mob = pd.read_csv(
            GENERAL_MOBILITY_FILE,
            usecols=['origin_county', 'destination_county', 'estimated_weekly_visits'],
            dtype={'origin_county': str, 'destination_county': str}
        )
        mob['origin'] = _fips_series(mob['origin_county']).to_numpy()
        mob['dest'] = _fips_series(mob['destination_county']).to_numpy()
        mob['flow'] = pd.to_numeric(
            mob['estimated_weekly_visits'], errors='coerce'
        ).fillna(0.0)
        mob = mob[(mob['flow'] > 0) & (mob['origin'] != mob['dest'])].copy()

        # IMPORTANT: denominator is all cross-county outgoing mobility in the
        # full national file, not only destinations retained in the model panel.
        full_out = mob.groupby('origin', sort=False)['flow'].sum()
        self.general_out_totals, inv = _safe_origin_denominator(self.cfips, full_out)

        oi = mob['origin'].map(self.fips_to_idx)
        dj = mob['dest'].map(self.fips_to_idx)
        keep = oi.notna() & dj.notna()

        rows = oi[keep].astype(int).to_numpy()
        cols = dj[keep].astype(int).to_numpy()
        vals = mob.loc[keep, 'flow'].to_numpy(dtype=float)

        raw = csr_matrix((vals, (rows, cols)), shape=(self.n, self.n))
        raw.sum_duplicates()
        raw.setdiag(0.0)
        raw.eliminate_zeros()

        # Q[i,j] is the fraction of ALL cross-county mobility from model county
        # i that goes to model county j. Row sums can be <1 when trips leave the
        # analytic panel; those trips are intentionally not renormalized away.
        self.Q_general = raw.multiply(inv[:, None]).tocsr()
        self.Q_general.eliminate_zeros()

        origin_cov = int(np.sum(self.general_out_totals > 0))
        print(
            f'general mobility: {self.Q_general.nnz:,} panel cross-county links; '
            f'{origin_cov:,}/{self.n:,} model origins have outgoing mobility',
            flush=True
        )

    def _load_pharmacy_od(self):
        if not PHARMACY_OD_FILE.exists():
            raise FileNotFoundError(
                f'Missing pharmacy OD file: {PHARMACY_OD_FILE}\n'
                'Put county_to_county_pharmacy_counts.csv in the MeaslesUS project root.'
            )

        ph = pd.read_csv(
            PHARMACY_OD_FILE,
            usecols=['origin_county', 'dest_county', 'visitor_count'],
            dtype={'origin_county': str, 'dest_county': str}
        )
        ph['origin'] = _fips_series(ph['origin_county']).to_numpy()
        ph['dest'] = _fips_series(ph['dest_county']).to_numpy()
        ph['flow'] = pd.to_numeric(ph['visitor_count'], errors='coerce').fillna(0.0)
        ph = ph[ph['flow'] > 0].copy()

        # Full outgoing pharmacy use INCLUDING origin==destination. This gives
        # an empirical stay-local component analogous to the PCS stay-home term.
        full_out = ph.groupby('origin', sort=False)['flow'].sum()
        self.pharmacy_out_totals, inv = _safe_origin_denominator(self.cfips, full_out)

        # Only cross-county j->i edges contribute to first-case exposure.
        cross = ph[ph['origin'] != ph['dest']].copy()
        oi = cross['origin'].map(self.fips_to_idx)
        dj = cross['dest'].map(self.fips_to_idx)
        keep = oi.notna() & dj.notna()

        rows = oi[keep].astype(int).to_numpy()
        cols = dj[keep].astype(int).to_numpy()
        vals = cross.loc[keep, 'flow'].to_numpy(dtype=float)

        raw = csr_matrix((vals, (rows, cols)), shape=(self.n, self.n))
        raw.sum_duplicates()
        raw.setdiag(0.0)
        raw.eliminate_zeros()

        # MCS probability matrix: PharmProb[j,i] = fraction of ALL pharmacy
        # visitors from origin/case county j observed at destination county i.
        # Because full_out includes local pharmacy use and out-of-panel
        # destinations, rows are intentionally allowed to sum to <1 here.
        self.PharmProb = raw.multiply(inv[:, None]).tocsr()
        self.PharmProb.eliminate_zeros()

        origin_cov = int(np.sum(self.pharmacy_out_totals > 0))
        self_share = (
            ph.loc[ph['origin'] == ph['dest'], 'flow'].sum() / ph['flow'].sum()
            if ph['flow'].sum() > 0 else np.nan
        )
        print(
            f'pharmacy MCS: {self.PharmProb.nnz:,} panel cross-county OD links; '
            f'{origin_cov:,}/{self.n:,} model origins represented; '
            f'{100*self_share:.1f}% of pharmacy visitors are within-county in the full file',
            flush=True
        )

    def _features(self):
        n, W, D = self.n, self.W, self.D

        def decayed(tau, L=8):
            R = np.zeros((n, W + 1), dtype=float)
            for t in range(W + 1):
                for k in range(1, L + 1):
                    if t-k >= 0:
                        R[:, t] += self.cw[:, t-k] * np.exp(-(k-1)/tau)
            return R

        self.Rs = {tau: decayed(tau) for tau in TAUS}

        # DG: exactly boss distance gravity.
        self.DG = {}
        for g in GAMMAS:
            K = (D + 10.0) ** (-g) * 1e3
            np.fill_diagonal(K, 0.0)
            for tau, R in self.Rs.items():
                self.DG[(g, tau)] = (K @ R).astype(np.float32)

        # PCS: exactly boss synthetic population/distance care-seeking.
        self.PCS = {}
        for a in CARE_A:
            pa = self.pop ** a
            for rho in CARE_RHO:
                A = pa[:, None] * np.exp(-D / rho)
                np.fill_diagonal(A, 0.0)
                den = A.sum(axis=0) + pa
                Pm = A / den[None, :]
                for tau, R in self.Rs.items():
                    self.PCS[(a, rho, tau)] = (Pm @ R).astype(np.float32)

        # MG: agreed normalized general-mobility gravity.
        self.MG = {}
        for beta in MOB_EXPONENTS:
            Wmob = self.Q_general.copy().astype(float)
            Wmob.data = Wmob.data ** beta
            # Constant numerical rescaling only. It does not change ranks of
            # edges for a given beta; fitted kappa_MG absorbs the constant.
            med = np.median(Wmob.data) if Wmob.data.size else 1.0
            if not np.isfinite(med) or med <= 0:
                med = 1.0
            Wmob.data /= med
            for tau, R in self.Rs.items():
                self.MG[(beta, tau)] = (Wmob @ R).astype(np.float32)

        # MCS: empirical pharmacy j->i probabilities applied to recent cases j.
        # Transpose is essential: rows of PharmProb are case origins j, columns
        # are destination/at-risk counties i.
        self.MCS = {}
        Pt = self.PharmProb.T.tocsr()
        for tau, R in self.Rs.items():
            self.MCS[tau] = (Pt @ R).astype(np.float32)

        # Original simple benchmark feature retained for compatible result file.
        d1 = np.full(len(self.tt), 3000.0)
        for t in range(1, W + 1):
            k = np.where(self.tt == t)[0]
            rec = np.where(
                self.cum[:, t] - self.cum[:, max(0, t-3)] > 0
            )[0]
            if len(rec):
                Dr = D[np.ix_(self.ii[k], rec)].copy()
                Dr[Dr == 0] = np.inf
                d1[k] = Dr.min(axis=1)
        self.d1 = d1

    def build(self, model, h):
        """Return row-aligned DG, PCS, MG, MCS for one factorial cell."""
        tau = h['tau']
        z = np.zeros(len(self.tt), dtype=float)

        g = h.get('gamma')
        DG = (
            self.DG[(g, tau)][self.ii, self.tt].astype(float)
            if model.startswith('DG') else z.copy()
        )

        if model.endswith('PCS'):
            a = h['care_a']
            rho = h['care_rho']
            PCS = self.PCS[(a, rho, tau)][self.ii, self.tt].astype(float)
        else:
            PCS = z.copy()

        if model.startswith('MG'):
            beta = h['mob_beta']
            MG = self.MG[(beta, tau)][self.ii, self.tt].astype(float)
        else:
            MG = z.copy()

        MCS = (
            self.MCS[tau][self.ii, self.tt].astype(float)
            if model.endswith('MCS') else z.copy()
        )
        return DG, PCS, MG, MCS


def hazard(th, DG, PCS, MG, MCS, P):
    # [ln_mu, ln_kDG, ln_kPCS, ln_kMG, ln_kMCS, alpha]
    lm, lkdg, lkpcs, lkmg, lkmcs, alpha = th
    return (
        P**alpha * (
            np.exp(lm) + np.exp(lkdg)*DG + np.exp(lkmg)*MG
        )
        + np.exp(lkpcs)*PCS
        + np.exp(lkmcs)*MCS
    )


def nll(th, M, rows, DG, PCS, MG, MCS):
    lam = hazard(
        th,
        DG[rows], PCS[rows], MG[rows], MCS[rows], M.P[rows]
    )
    p = np.clip(1 - np.exp(-lam), 1e-12, 1-1e-9)
    y = M.y[rows]
    return (
        -(y*np.log(p) + (1-y)*np.log1p(-p)).sum()
        + 0.05*(th[5]-1.0)**2
    )


def fit(M, rows, model, h, x0=None):
    DG, PCS, MG, MCS = M.build(model, h)
    b = [(-16, 0), (-16, 4), (-16, 4), (-16, 4), (-16, 4), (0, 2)]

    if model.startswith('MG'):
        b[1] = (-16, -16)  # DG off
    else:
        b[3] = (-16, -16)  # MG off

    if model.endswith('MCS'):
        b[2] = (-16, -16)  # PCS off
    else:
        b[4] = (-16, -16)  # MCS off

    if x0 is None:
        x0 = np.array([-9, -5, -5, -5, -5, 0.6], dtype=float)
    else:
        x0 = np.asarray(x0, dtype=float)
    x0 = np.clip(x0, [lo for lo, _ in b], [hi for _, hi in b])

    r = minimize(
        nll, x0,
        args=(M, rows, DG, PCS, MG, MCS),
        method='L-BFGS-B', bounds=b
    )
    return r.x, r.fun


def _boss_v2_grid():
    for g in GAMMAS:
        for tau in TAUS:
            for a in CARE_A:
                for rho in CARE_RHO:
                    yield dict(
                        gamma=g, tau=tau,
                        care_a=a, care_rho=rho,
                        mob_beta=None
                    )


def tune_factorial_locked(M, mask=None, prefix=''):
    """
    Select one locked definition of each factor on the training data.

    1) Tune DG+PCS exactly as boss V2.
    2) Holding its tau/a/rho fixed, select beta for MG+PCS.
    3) Reuse the resulting DG/MG definitions unchanged in the MCS cells.
    """
    if mask is None:
        trn = np.where(M.lab & (M.tt < HOLD))[0]
    else:
        trn = np.where(M.lab & mask)[0]

    # Step 1: exact boss V2 tuning.
    base_cand = []
    for h in _boss_v2_grid():
        th, f = fit(M, trn, 'DG+PCS', h)
        base_cand.append((f, h, th))
    base_f, base_h, base_th = min(base_cand, key=lambda z: z[0])
    print(
        f"{prefix}DG+PCS boss tuning: "
        f"gamma={base_h['gamma']}, tau={base_h['tau']}, "
        f"care_a={base_h['care_a']}, care_rho={base_h['care_rho']} "
        f"trainNLL={base_f:.1f}",
        flush=True
    )

    # Step 2: MG beta only; PCS and tau are literally fixed to boss selection.
    mg_cand = []
    for beta in MOB_EXPONENTS:
        h = dict(
            gamma=None,
            tau=base_h['tau'],
            care_a=base_h['care_a'],
            care_rho=base_h['care_rho'],
            mob_beta=beta
        )
        th, f = fit(M, trn, 'MG+PCS', h)
        mg_cand.append((f, h, th))
    mg_f, mg_h, mg_th = min(mg_cand, key=lambda z: z[0])
    print(
        f"{prefix}MG beta tuning with PCS locked: "
        f"mob_beta={mg_h['mob_beta']} trainNLL={mg_f:.1f}",
        flush=True
    )

    # Step 3: lock component definitions across the 2x2 cells.
    locked = {
        'DG+PCS': dict(base_h),
        'MG+PCS': dict(mg_h),
        'DG+MCS': dict(
            gamma=base_h['gamma'], tau=base_h['tau'],
            care_a=None, care_rho=None, mob_beta=None
        ),
        'MG+MCS': dict(
            gamma=None, tau=base_h['tau'],
            care_a=None, care_rho=None, mob_beta=mg_h['mob_beta']
        ),
    }

    best = {}
    for model in MODELS:
        # Refit each factorial cell on identical training rows with locked
        # structural definitions. Coefficients remain free within each cell.
        start = base_th if model == 'DG+PCS' else (mg_th if model == 'MG+PCS' else None)
        th, f = fit(M, trn, model, locked[model], x0=start)
        best[model] = (locked[model], th)
        print(
            f'{prefix}locked {model}: {locked[model]} trainNLL={f:.1f}',
            flush=True
        )
    return best


def predict_block(M, model, h, th, rows):
    DG, PCS, MG, MCS = M.build(model, h)
    lam = hazard(th, DG[rows], PCS[rows], MG[rows], MCS[rows], M.P[rows])
    return 1 - np.exp(-lam)


def rolling(M, best, scope):
    out = {}
    for model in MODELS:
        h, th0 = best[model]
        p = np.full(len(M.tt), np.nan)
        th = th0.copy()
        for t0 in range(TS, M.W, STEP):
            trm = {
                'pooled': np.ones(len(M.tt), dtype=bool),
                'focal': M.reg,
                'oor': ~M.reg,
            }[scope]
            prm = {
                'pooled': np.ones(len(M.tt), dtype=bool),
                'focal': M.reg,
                'oor': M.reg,
            }[scope]
            rows = np.where(M.lab & (M.tt < t0) & trm)[0]
            te = np.where(
                (M.tt >= t0) &
                (M.tt < min(t0 + STEP, M.W)) &
                prm
            )[0]
            th, _ = fit(M, rows, model, h, x0=th)
            if len(te):
                p[te] = predict_block(M, model, h, th, te)
        out[model] = p
    return out


def calibrate(M, p):
    # Same rolling multiplicative hazard recalibration as boss package.
    q = np.full_like(p, np.nan)
    for grp in (True, False):
        gm = (M.reg == grp) & np.isfinite(p)
        if gm.sum() == 0:
            continue
        lam = -np.log1p(-np.clip(p, 0, 1-1e-12))
        for t0 in range(TS, M.W, STEP):
            blk = gm & (M.tt >= t0) & (M.tt < t0 + STEP)
            past = gm & (M.tt < t0) & M.lab
            scale = 1.0
            if (t0-TS) >= 12 and past.sum() > 0 and p[past].sum() > 0:
                scale = M.y[past].sum() / p[past].sum()
            q[blk] = 1 - np.exp(-scale * lam[blk])
    return q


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
            top = max(1, int(np.ceil(f*len(k))))
            r.append(yy[o[:top]].sum())
        rows.append(r)
    return np.asarray(rows, dtype=float)


def boot_cap(ws, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(ws)
    idx = rng.integers(0, n, (B, n))
    ev = ws[idx, 2].sum(axis=1)
    h10 = ws[idx, 3].sum(axis=1) / ev
    h25 = ws[idx, 4].sum(axis=1) / ev
    return h10, h25


def metric_row(M, score, mask, setting, model):
    ws = weekstats(M, score, mask)
    ev = ws[:, 2].sum()
    h10, h25 = boot_cap(ws, B=2000, seed=0)
    a = mask & np.isfinite(score)
    auc = roc_auc_score(M.y[a], score[a]) if M.y[a].sum() > 0 else np.nan
    return dict(
        setting=setting,
        model=model,
        events=int(ev),
        AUC=auc,
        top10=100*ws[:, 3].sum()/ev,
        top10_lo=100*np.percentile(h10, 2.5),
        top10_hi=100*np.percentile(h10, 97.5),
        top25=100*ws[:, 4].sum()/ev,
        top25_lo=100*np.percentile(h25, 2.5),
        top25_hi=100*np.percentile(h25, 97.5),
        pred_over_actual=score[a].sum()/M.y[a].sum(),
    )


def paired_rows(M, scores, mask, setting):
    """True factorial contrasts: component definitions are locked within setting."""
    comparisons = [
        ('MG+PCS', 'DG+PCS', 'DG→MG with PCS fixed'),
        ('MG+MCS', 'DG+MCS', 'DG→MG with MCS fixed'),
        ('DG+MCS', 'DG+PCS', 'PCS→MCS with DG fixed'),
        ('MG+MCS', 'MG+PCS', 'PCS→MCS with MG fixed'),
    ]

    rows = []
    wk = np.unique(M.tt[mask])
    row_by_week = {w: np.where(mask & (M.tt == w))[0] for w in wk}
    auc_rng = np.random.default_rng(3)

    for a, b, contrast in comparisons:
        sa, sb = scores[a], scores[b]
        wa = weekstats(M, sa, mask)
        wb = weekstats(M, sb, mask)

        n = len(wa)
        idx = np.random.default_rng(7).integers(0, n, (2000, n))
        ev = wa[idx, 2].sum(axis=1)
        for col, metric in ((3, 'top10'), (4, 'top25')):
            da = wa[idx, col].sum(axis=1)/ev
            db = wb[idx, col].sum(axis=1)/ev
            d = da-db
            pt = 100*(
                wa[:, col].sum()/wa[:, 2].sum()
                - wb[:, col].sum()/wb[:, 2].sum()
            )
            rows.append(dict(
                setting=setting, contrast=contrast, a=a, b=b,
                metric=metric, diff=pt,
                lo=100*np.percentile(d, 2.5),
                hi=100*np.percentile(d, 97.5),
                P_a_better=(d > 0).mean()
            ))

        ok = np.isfinite(sa) & np.isfinite(sb)
        dauc = []
        for _ in range(300):
            sampled = auc_rng.choice(wk, len(wk), replace=True)
            ix = np.concatenate([row_by_week[w] for w in sampled])
            ix = ix[ok[ix]]
            if M.y[ix].sum() > 0 and M.y[ix].sum() < len(ix):
                dauc.append(
                    roc_auc_score(M.y[ix], sa[ix])
                    - roc_auc_score(M.y[ix], sb[ix])
                )
        ia = np.where(mask & ok)[0]
        pt = (
            roc_auc_score(M.y[ia], sa[ia])
            - roc_auc_score(M.y[ia], sb[ia])
        )
        rows.append(dict(
            setting=setting, contrast=contrast, a=a, b=b,
            metric='AUC', diff=pt,
            lo=np.percentile(dauc, 2.5),
            hi=np.percentile(dauc, 97.5),
            P_a_better=(np.asarray(dauc) > 0).mean()
        ))
    return rows


def hyper_table(best_primary, best_spatial):
    rows = []
    for training, best in [
        ('pooled_tuning_weeks_0_44', best_primary),
        ('other_states_spatial_tuning', best_spatial)
    ]:
        for model in MODELS:
            h, th = best[model]
            rows.append(dict(
                training=training,
                model=model,
                gamma=h.get('gamma'),
                tau=h.get('tau'),
                care_a=h.get('care_a'),
                care_rho=h.get('care_rho'),
                mob_beta=h.get('mob_beta'),
                ln_mu=th[0],
                ln_kappa_DG=th[1],
                ln_kappa_PCS=th[2],
                ln_kappa_MG=th[3],
                ln_kappa_MCS=th[4],
                alpha=th[5]
            ))
    return pd.DataFrame(rows)


def write_metadata(outdir, M, best, best_sp):
    lines = [
        'CORRECT 2x2 MOBILITY EXPERIMENT',
        '',
        'DG+PCS = boss distance gravity + boss synthetic population/distance care-seeking',
        'MG+PCS = normalized general-mobility gravity + boss synthetic care-seeking',
        'DG+MCS = boss distance gravity + empirical pharmacy OD care-seeking',
        'MG+MCS = normalized general-mobility gravity + empirical pharmacy OD care-seeking',
        '',
        'Non-citizen, Anabaptist and SVI are OFF.',
        '',
        f'General mobility source: {GENERAL_MOBILITY_FILE.name}',
        f'Pharmacy MCS source: {PHARMACY_OD_FILE.name}',
        'MCS normalization: visitor_count(j->i) / all pharmacy visitor_count leaving j, including j->j.',
        'MG normalization: trips(i->j) / all cross-county general trips leaving i.',
        'Both denominators are calculated from the full source files before restricting edges to model counties.',
        '',
        'Hyperparameter locking:',
        '  - DG+PCS tuned exactly as boss V2.',
        '  - MG+PCS holds tau/care_a/care_rho at boss values and tunes only mob_beta.',
        '  - DG/MG definitions are then reused unchanged in the MCS cells.',
        '',
        'PRIMARY LOCKS:',
    ]
    for model in MODELS:
        lines.append(f'  {model}: {best[model][0]}')
    lines += ['', 'SPATIAL-HOLDOUT LOCKS:']
    for model in MODELS:
        lines.append(f'  {model}: {best_sp[model][0]}')
    (outdir / 'mobility_2x2_pharmacy_metadata.txt').write_text(
        '\n'.join(lines), encoding='utf-8'
    )


def main(tag):
    t0 = time.time()
    print('INPUT AUDIT:')
    print(f'  DG: boss distance model from {tag}/D.npy')
    print(f'  PCS: boss population/distance Huff care-seeking from panel population + D.npy')
    print(f'  MG: {GENERAL_MOBILITY_FILE.name}')
    print(f'  MCS: {PHARMACY_OD_FILE.name} (empirical pharmacy OD)')
    print('  Static social predictors: OFF')
    print('  Unapproved proxy substitutions: NONE\n', flush=True)

    M = Panel(tag)
    print(
        'panel', tag, M.n, M.W,
        'rows', len(M.tt),
        'events', int(M.y[M.lab].sum()),
        'focal events', int(M.y[M.lab & M.reg].sum()),
        flush=True
    )

    # Primary tuning: boss V2 first, then beta only with PCS locked.
    best = tune_factorial_locked(M)
    print('primary locked tuning done', round(time.time()-t0), 's', flush=True)

    # Rolling designs use the same locked component definitions.
    res = {}
    for scope in ('pooled', 'focal', 'oor'):
        raw = rolling(M, best, scope)
        res[scope] = {
            'raw': raw,
            'cal': {m: calibrate(M, p) for m, p in raw.items()}
        }
        print('scope', scope, 'done', round(time.time()-t0), 's', flush=True)

    # Static spatial holdout: derive locks using only non-focal states.
    spatial_mask = M.lab & ~M.reg
    best_sp = tune_factorial_locked(M, mask=spatial_mask, prefix='spatial ')
    spatial_scores = {}
    spatial_params = {}
    tr = np.where(spatial_mask)[0]
    te = np.where(M.lab & M.reg)[0]
    for model in MODELS:
        h, th0 = best_sp[model]
        th, f = fit(M, tr, model, h, x0=th0)
        p = np.full(len(M.tt), np.nan)
        p[te] = predict_block(M, model, h, th, te)
        spatial_scores[model] = p
        spatial_params[model] = (h, th)
    print('spatial holdout done', round(time.time()-t0), 's', flush=True)

    # Full-data fits only for interpretation; headline tests remain out-of-sample.
    full_fit = {}
    all_rows = np.where(M.lab)[0]
    for model in MODELS:
        h, th0 = best[model]
        th, f = fit(M, all_rows, model, h, x0=th0)
        full_fit[model] = (h, th)

    outdir = Path(HERE) / tag
    result = dict(
        definitions={
            'DG': 'boss inverse-distance gravity',
            'PCS': 'boss synthetic population/distance Huff care-seeking',
            'MG': 'origin-normalized general mobility gravity',
            'MCS': 'origin-normalized empirical pharmacy OD care-seeking',
        },
        source_files={
            'MG': str(GENERAL_MOBILITY_FILE),
            'MCS': str(PHARMACY_OD_FILE),
        },
        best=best,
        best_spatial=best_sp,
        res=res,
        spatial_scores=spatial_scores,
        spatial_params=spatial_params,
        full_fit=full_fit,
        tt=M.tt, ii=M.ii, y=M.y, lab=M.lab, reg=M.reg,
        P=M.P, d1=M.d1, rnd=M.rnd, W=M.W,
    )
    pd.to_pickle(result, outdir / 'results_2x2_pharmacy.pkl')

    hold = M.lab & (M.tt >= HOLD)
    val = M.lab & (M.tt >= TS) & (M.tt < HOLD)
    focal_all = M.lab & M.reg
    focal_val = val & M.reg

    table_rows = []
    for model in MODELS:
        table_rows.append(metric_row(
            M, res['pooled']['cal'][model], hold,
            'Nationwide forward holdout wk45+', model
        ))
        table_rows.append(metric_row(
            M, res['pooled']['cal'][model], val,
            'Nationwide validation wk8-44', model
        ))
        table_rows.append(metric_row(
            M, spatial_scores[model], focal_all,
            'Spatial holdout TX/NM/KS: trained on other states', model
        ))
        table_rows.append(metric_row(
            M, res['pooled']['cal'][model], focal_val,
            'TX/NM/KS wk8-44: trained on all states', model
        ))
        table_rows.append(metric_row(
            M, res['focal']['cal'][model], focal_val,
            'TX/NM/KS wk8-44: trained on TX/NM/KS only', model
        ))
        table_rows.append(metric_row(
            M, res['oor']['cal'][model], focal_val,
            'TX/NM/KS wk8-44: rolling train on other states', model
        ))

    T = pd.DataFrame(table_rows)
    T.to_csv(outdir / 'mobility_2x2_pharmacy_table.csv', index=False)

    paired = []
    paired += paired_rows(
        M, res['pooled']['cal'], hold,
        'Nationwide forward holdout wk45+'
    )
    paired += paired_rows(
        M, res['pooled']['cal'], val,
        'Nationwide validation wk8-44'
    )
    paired += paired_rows(
        M, spatial_scores, focal_all,
        'Spatial holdout TX/NM/KS'
    )
    Ptab = pd.DataFrame(paired)
    Ptab.to_csv(outdir / 'mobility_2x2_pharmacy_paired.csv', index=False)

    H = hyper_table(best, best_sp)
    H.to_csv(outdir / 'mobility_2x2_pharmacy_hyperparameters.csv', index=False)
    write_metadata(outdir, M, best, best_sp)

    pd.set_option('display.width', 220)
    pd.set_option('display.max_columns', 20)
    headline = T[T.setting.isin([
        'Nationwide forward holdout wk45+',
        'Nationwide validation wk8-44',
        'Spatial holdout TX/NM/KS: trained on other states'
    ])].copy()

    print('\n=== CORRECT 2x2 HEADLINE RESULTS ===')
    print('MCS = empirical pharmacy OD care-seeking\n')
    print(headline[[
        'setting', 'model', 'events', 'AUC',
        'top10', 'top10_lo', 'top10_hi',
        'top25', 'top25_lo', 'top25_hi'
    ]].round(3).to_string(index=False))

    print('\n=== PAIRED FACTORIAL CONTRASTS ===')
    print(Ptab.round(3).to_string(index=False))

    print('\n=== LOCKED STRUCTURAL HYPERPARAMETERS ===')
    print(H.round(3).to_string(index=False))

    print(f'\nSaved to: {outdir}')
    print(' - results_2x2_pharmacy.pkl')
    print(' - mobility_2x2_pharmacy_table.csv')
    print(' - mobility_2x2_pharmacy_paired.csv')
    print(' - mobility_2x2_pharmacy_hyperparameters.csv')
    print(' - mobility_2x2_pharmacy_metadata.txt')
    print('runtime', round(time.time()-t0), 's')


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'ks_latest'
    main(tag)
