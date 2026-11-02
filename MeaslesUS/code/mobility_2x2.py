"""
2x2 mobility experiment for the MeaslesUS county first-case model.

Four models, with non-citizen / Anabaptist / SVI terms deliberately OFF:

    DG+PCS : distance gravity + original population-based care-seeking (boss V2)
    MG+PCS : normalized mobility gravity + original population-based care-seeking
    DG+MCS : distance gravity + mobility-derived care-seeking
    MG+MCS : normalized mobility gravity + mobility-derived care-seeking

Functional forms
----------------
Recent cases R_jt are the same 8-week exponentially decayed series used by the
original model.

DG_it  = 1e3 * sum_{j != i} (d_ij + 10)^(-gamma) R_jt

MG_it  = sum_{j != i} q_ij^beta R_jt,
         q_ij = trips_ij / sum_{k != i} trips_ik
         (same normalized mobility-gravity definition used in the extension).

PCS_it = sum_{j != i} pi_{j->i} R_jt,
         with the original Huff-style population/distance probabilities.

MCS_it = sum_{j != i} m_{j->i} R_jt,
         m_{j->i} = trips_{j->i} / sum_k trips_{j->k}.
         The denominator includes within-county trips, which play the role of
         the original PCS stay-home option; the diagonal itself contributes 0.

All four use the same hazard placement as the original V2 model:

lambda_it = P_i^alpha * (mu + kappa_G * gravity_it) + kappa_C * care_it

where "gravity" is DG or MG and "care" is PCS or MCS.

Usage in Spyder from the MeaslesUS project root:
    %run code/mobility_2x2.py ks_latest

Outputs are written to <project>/ks_latest/:
    results_2x2.pkl
    mobility_2x2_table.csv
    mobility_2x2_paired.csv
    mobility_2x2_hyperparameters.csv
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

MOBILITY_FILE = Path(HERE) / 'county_od_2024-10-07.csv.gz'

# Keep the primary MG grid identical to the normalized-mobility extension.
# If 0.5 is again selected at the lower bound, a later sensitivity run can
# expand this below 0.5 without changing the primary 2x2 experiment.
MOB_EXPONENTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
TAUS = (1.5, 3.0)
GAMMAS = (1.5, 2.2, 3.0)
CARE_A = (0.5, 1.0)
CARE_RHO = (50.0, 100.0, 200.0)

MODELS = ('DG+PCS', 'MG+PCS', 'DG+MCS', 'MG+MCS')


def _fips(x):
    return (
        pd.Series(x)
        .astype(str)
        .str.replace(r'\.0$', '', regex=True)
        .str.zfill(5)
        .values
    )


class Panel:
    def __init__(self, tag):
        d = Path(HERE) / tag
        self.c = pd.read_pickle(d / 'c.pkl')
        self.cw = np.load(d / 'cw.npy')
        self.D = np.load(d / 'D.npy').astype(float)
        self.ends = pd.read_pickle(d / 'ends.pkl')

        self.n, self.W = self.cw.shape
        self.pop = self.c.E_TOTPOP.values.astype(float) / 1e5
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

        self._load_mobility()
        self._features()

    def _load_mobility(self):
        if not MOBILITY_FILE.exists():
            raise FileNotFoundError(
                f'Missing mobility file: {MOBILITY_FILE}\n'
                'Put county_od_2024-10-07.csv.gz in the MeaslesUS project root.'
            )

        mob = pd.read_csv(
            MOBILITY_FILE,
            usecols=['origin_county', 'destination_county', 'estimated_weekly_visits'],
            dtype={'origin_county': str, 'destination_county': str}
        )
        mob['origin'] = _fips(mob['origin_county'])
        mob['dest'] = _fips(mob['destination_county'])
        mob['flow'] = pd.to_numeric(
            mob['estimated_weekly_visits'], errors='coerce'
        ).fillna(0.0)
        mob = mob[mob['flow'] > 0].copy()

        cfips = _fips(self.c['fips'])
        idx = {f: i for i, f in enumerate(cfips)}
        oi = mob['origin'].map(idx)
        dj = mob['dest'].map(idx)
        keep = oi.notna() & dj.notna()

        rows = oi[keep].astype(int).to_numpy()
        cols = dj[keep].astype(int).to_numpy()
        vals = mob.loc[keep, 'flow'].to_numpy(dtype=float)

        # Full panel-to-panel OD matrix, INCLUDING diagonal trips.
        self.mob_all = csr_matrix((vals, (rows, cols)), shape=(self.n, self.n))
        self.mob_all.sum_duplicates()
        self.mob_all.eliminate_zeros()

        # Cross-county matrix for MG.
        self.mob_cross = self.mob_all.copy().tocsr()
        self.mob_cross.setdiag(0.0)
        self.mob_cross.eliminate_zeros()

        represented = np.unique(np.r_[rows, cols]).size
        print(
            f'mobility network: {self.mob_cross.nnz:,} cross-county OD links; '
            f'{represented:,}/{self.n:,} model counties represented',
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

        # Distance gravity.
        self.DG = {}
        for g in GAMMAS:
            K = (D + 10.0) ** (-g) * 1e3
            np.fill_diagonal(K, 0.0)
            for tau, R in self.Rs.items():
                self.DG[(g, tau)] = (K @ R).astype(np.float32)

        # Original population-based care-seeking (PCS), exactly as boss V2.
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

        # Mobility gravity (MG): origin-normalized CROSS-COUNTY shares.
        # Rows i = at-risk origin; columns j = destination / case county.
        cross_tot = np.asarray(self.mob_cross.sum(axis=1)).ravel().astype(float)
        inv = np.zeros_like(cross_tot)
        ok = cross_tot > 0
        inv[ok] = 1.0 / cross_tot[ok]
        Q = self.mob_cross.multiply(inv[:, None]).tocsr()

        self.MG = {}
        for beta in MOB_EXPONENTS:
            Wmob = Q.copy().astype(float)
            Wmob.data = Wmob.data ** beta
            med = np.median(Wmob.data) if Wmob.data.size else 1.0
            if not np.isfinite(med) or med <= 0:
                med = 1.0
            # Numerical scale only; the fitted coefficient absorbs this constant.
            Wmob.data /= med
            for tau, R in self.Rs.items():
                self.MG[(beta, tau)] = (Wmob @ R).astype(np.float32)

        # Mobility-derived care-seeking (MCS): observed origin->destination
        # transition probabilities. Denominator INCLUDES within-county trips,
        # analogous to the stay-home option in PCS. Diagonal contribution itself
        # is then removed, since only j != i contributes to first-case exposure.
        all_tot = np.asarray(self.mob_all.sum(axis=1)).ravel().astype(float)
        inv_all = np.zeros_like(all_tot)
        ok = all_tot > 0
        inv_all[ok] = 1.0 / all_tot[ok]
        Prob = self.mob_all.multiply(inv_all[:, None]).tocsr()
        Prob.setdiag(0.0)
        Prob.eliminate_zeros()

        self.MCS = {}
        # Prob[j,i] = P(origin j travels to destination i), so transpose @ R
        # gives sum_j P(j->i) R_j for every destination i.
        Pt = Prob.T.tocsr()
        for tau, R in self.Rs.items():
            self.MCS[tau] = (Pt @ R).astype(np.float32)

        # Benchmark feature, retained only to make result files easy to compare
        # with the original package if desired.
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
        """Return row-aligned DG, PCS, MG, MCS for one model/hyperparameter set."""
        g = h.get('gamma')
        tau = h['tau']
        a = h.get('care_a')
        rho = h.get('care_rho')
        beta = h.get('mob_beta')

        z = np.zeros(len(self.tt), dtype=float)
        DG = self.DG[(g, tau)][self.ii, self.tt].astype(float) if g is not None else z.copy()
        PCS = self.PCS[(a, rho, tau)][self.ii, self.tt].astype(float) if a is not None else z.copy()
        MG = self.MG[(beta, tau)][self.ii, self.tt].astype(float) if beta is not None else z.copy()
        MCS = self.MCS[tau][self.ii, self.tt].astype(float) if 'MCS' in model else z.copy()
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
    # Same weak alpha penalty as the original model; no social-covariate ridge
    # because those variables are deliberately absent from this experiment.
    return (
        -(y*np.log(p) + (1-y)*np.log1p(-p)).sum()
        + 0.05*(th[5]-1.0)**2
    )


def fit(M, rows, model, h, x0=None):
    DG, PCS, MG, MCS = M.build(model, h)
    b = [(-16, 0), (-16, 4), (-16, 4), (-16, 4), (-16, 4), (0, 2)]

    # Switch off terms absent from each factorial cell.
    if model.startswith('MG'):
        b[1] = (-16, -16)  # no distance gravity
    else:
        b[3] = (-16, -16)  # no mobility gravity

    if model.endswith('MCS'):
        b[2] = (-16, -16)  # no population care-seeking
    else:
        b[4] = (-16, -16)  # no mobility care-seeking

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


def hyper_grid(model):
    if model == 'DG+PCS':
        for g in GAMMAS:
            for tau in TAUS:
                for a in CARE_A:
                    for rho in CARE_RHO:
                        yield dict(gamma=g, tau=tau, care_a=a, care_rho=rho, mob_beta=None)
    elif model == 'MG+PCS':
        for beta in MOB_EXPONENTS:
            for tau in TAUS:
                for a in CARE_A:
                    for rho in CARE_RHO:
                        yield dict(gamma=None, tau=tau, care_a=a, care_rho=rho, mob_beta=beta)
    elif model == 'DG+MCS':
        for g in GAMMAS:
            for tau in TAUS:
                yield dict(gamma=g, tau=tau, care_a=None, care_rho=None, mob_beta=None)
    elif model == 'MG+MCS':
        for beta in MOB_EXPONENTS:
            for tau in TAUS:
                yield dict(gamma=None, tau=tau, care_a=None, care_rho=None, mob_beta=beta)
    else:
        raise ValueError(model)


def tune(M, mask=None, prefix=''):
    if mask is None:
        trn = np.where(M.lab & (M.tt < HOLD))[0]
    else:
        trn = np.where(M.lab & mask)[0]

    best = {}
    for model in MODELS:
        cand = []
        for h in hyper_grid(model):
            th, f = fit(M, trn, model, h)
            cand.append((f, h, th))
        f, h, th = min(cand, key=lambda z: z[0])
        best[model] = (h, th)
        print(f'{prefix}tuned {model}: {h} trainNLL={f:.1f}', flush=True)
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
    # Same rolling multiplicative hazard recalibration as the boss package.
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
    """Factorial contrasts with week-resampling uncertainty."""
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

        # Same weeks/order by construction.
        n = len(wa)
        idx = np.random.default_rng(7).integers(0, n, (2000, n))
        ev = wa[idx, 2].sum(axis=1)
        for col, metric in ((3, 'top10'), (4, 'top25')):
            da = wa[idx, col].sum(axis=1)/ev
            db = wb[idx, col].sum(axis=1)/ev
            d = da-db
            pt = 100*(wa[:, col].sum()/wa[:, 2].sum() - wb[:, col].sum()/wb[:, 2].sum())
            rows.append(dict(
                setting=setting, contrast=contrast, a=a, b=b,
                metric=metric, diff=pt,
                lo=100*np.percentile(d, 2.5), hi=100*np.percentile(d, 97.5),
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
                    roc_auc_score(M.y[ix], sa[ix]) -
                    roc_auc_score(M.y[ix], sb[ix])
                )
        ia = np.where(mask & ok)[0]
        pt = (
            roc_auc_score(M.y[ia], sa[ia]) -
            roc_auc_score(M.y[ia], sb[ia])
        )
        rows.append(dict(
            setting=setting, contrast=contrast, a=a, b=b,
            metric='AUC', diff=pt,
            lo=np.percentile(dauc, 2.5), hi=np.percentile(dauc, 97.5),
            P_a_better=(np.asarray(dauc) > 0).mean()
        ))
    return rows


def hyper_table(best_primary, best_spatial):
    rows = []
    for training, best in [('pooled_tuning_weeks_0_44', best_primary),
                           ('other_states_spatial_tuning', best_spatial)]:
        for model in MODELS:
            h, th = best[model]
            rows.append(dict(
                training=training,
                model=model,
                gamma=h.get('gamma'), tau=h.get('tau'),
                care_a=h.get('care_a'), care_rho=h.get('care_rho'),
                mob_beta=h.get('mob_beta'),
                ln_mu=th[0], ln_kappa_DG=th[1], ln_kappa_PCS=th[2],
                ln_kappa_MG=th[3], ln_kappa_MCS=th[4], alpha=th[5]
            ))
    return pd.DataFrame(rows)


def main(tag):
    t0 = time.time()
    M = Panel(tag)
    print(
        'panel', tag, M.n, M.W,
        'rows', len(M.tt),
        'events', int(M.y[M.lab].sum()),
        'focal events', int(M.y[M.lab & M.reg].sum()),
        flush=True
    )

    # Primary tuning uses weeks <45 on all included states, exactly like boss V2.
    best = tune(M)
    print('primary tuning done', round(time.time()-t0), 's', flush=True)

    # Rolling designs.
    res = {}
    for scope in ('pooled', 'focal', 'oor'):
        raw = rolling(M, best, scope)
        res[scope] = {
            'raw': raw,
            'cal': {m: calibrate(M, p) for m, p in raw.items()}
        }
        print('scope', scope, 'done', round(time.time()-t0), 's', flush=True)

    # Static spatial holdout: tune and fit only on non-focal states, score focal.
    spatial_mask = M.lab & ~M.reg
    best_sp = tune(M, mask=spatial_mask, prefix='spatial ')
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

    # Full-data parameters, useful for interpretation but not used for headline tests.
    full_fit = {}
    all_rows = np.where(M.lab)[0]
    for model in MODELS:
        h, th0 = best[model]
        th, f = fit(M, all_rows, model, h, x0=th0)
        full_fit[model] = (h, th)

    outdir = Path(HERE) / tag
    result = dict(
        best=best, best_spatial=best_sp, res=res,
        spatial_scores=spatial_scores, spatial_params=spatial_params,
        full_fit=full_fit,
        tt=M.tt, ii=M.ii, y=M.y, lab=M.lab, reg=M.reg,
        P=M.P, d1=M.d1, rnd=M.rnd, W=M.W,
    )
    pd.to_pickle(result, outdir / 'results_2x2.pkl')

    # ---------- Results tables ----------
    hold = M.lab & (M.tt >= HOLD)
    val = M.lab & (M.tt >= TS) & (M.tt < HOLD)
    focal_all = M.lab & M.reg
    focal_val = val & M.reg

    table_rows = []
    # Headline nationwide tests.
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
    T.to_csv(outdir / 'mobility_2x2_table.csv', index=False)

    # Paired factorial contrasts for the three most important evaluation settings.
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
    P = pd.DataFrame(paired)
    P.to_csv(outdir / 'mobility_2x2_paired.csv', index=False)

    H = hyper_table(best, best_sp)
    H.to_csv(outdir / 'mobility_2x2_hyperparameters.csv', index=False)

    # Print the three headline contexts in a compact form.
    pd.set_option('display.width', 220)
    pd.set_option('display.max_columns', 20)
    headline = T[T.setting.isin([
        'Nationwide forward holdout wk45+',
        'Nationwide validation wk8-44',
        'Spatial holdout TX/NM/KS: trained on other states'
    ])].copy()
    print('\n=== 2x2 HEADLINE RESULTS ===')
    print(headline[[
        'setting', 'model', 'events', 'AUC',
        'top10', 'top10_lo', 'top10_hi',
        'top25', 'top25_lo', 'top25_hi'
    ]].round(3).to_string(index=False))

    print('\n=== PAIRED FACTORIAL CONTRASTS ===')
    print(P.round(3).to_string(index=False))

    print('\n=== SELECTED HYPERPARAMETERS ===')
    print(H.round(3).to_string(index=False))

    print(f'\nSaved to: {outdir}')
    print(' - results_2x2.pkl')
    print(' - mobility_2x2_table.csv')
    print(' - mobility_2x2_paired.csv')
    print(' - mobility_2x2_hyperparameters.csv')
    print('runtime', round(time.time()-t0), 's')


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'ks_latest'
    main(tag)
