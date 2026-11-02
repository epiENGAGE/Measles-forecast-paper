"""
Estimator comparison for the MeaslesUS county first-case model.

PURPOSE
-------
Hold predictor information fixed at the best corrected 2x2 specification:

    MG + PCS

where
    MG  = normalized general-mobility gravity
    PCS = boss population/distance Huff care-seeking

and compare alternative fitting methods against the existing custom hazard model.

No SVI, non-citizen, Anabaptist, MCS, or other new predictors are used.

FEATURES GIVEN TO EVERY ALTERNATIVE ESTIMATOR
----------------------------------------------
    1) log population
    2) MG exposure (raw model exposure; training-set standardized within each fit)
    3) PCS exposure (raw model exposure; training-set standardized within each fit)

The original hazard model remains the benchmark and is read directly from
results_2x2_pharmacy.pkl.  The alternative methods therefore change the
statistical functional form / estimator, not the data or exposure definitions.

METHODS
-------
    hazard_MG+PCS     existing custom complementary-log-log hazard benchmark
    cloglog_GLM       ordinary binomial GLM with complementary-log-log link
    logistic          ordinary unpenalized logistic regression
    firth_logistic    Firth bias-reduced logistic regression
    elastic_net       fixed elastic-net logistic regression (no tuning)
    GAM               additive cubic-spline logistic model (fixed specification)

DESIGN
------
Uses the same rolling origins and evaluation scopes as the corrected 2x2:
    - nationwide forward holdout, weeks 45+
    - nationwide validation, weeks 8-44
    - TX/NM/KS spatial holdout trained on other states
    - TX/NM/KS weeks 8-44 trained on all states
    - TX/NM/KS weeks 8-44 trained on TX/NM/KS only
    - TX/NM/KS weeks 8-44 rolling training on other states

For rolling predictions, the same boss multiplicative hazard recalibration is
applied after fitting.  Spatial-holdout predictions remain raw, matching the
boss design.

REQUIREMENTS
------------
Run the corrected 2x2 first so these exist:
    code/mobility_2x2_pharmacy.py
    <tag>/results_2x2_pharmacy.pkl

Usage from the MeaslesUS project root in Spyder:
    %run code/estimator_compare_mg_pcs.py ks_latest

Outputs:
    <tag>/estimator_compare_mg_pcs_table.csv
    <tag>/estimator_compare_mg_pcs_paired_vs_hazard.csv
    <tag>/estimator_compare_mg_pcs_predictions.pkl
    <tag>/estimator_compare_mg_pcs_metadata.txt
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, SplineTransformer

warnings.filterwarnings('ignore')

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from mobility_2x2_pharmacy import (  # noqa: E402
    Panel,
    TS,
    HOLD,
    STEP,
    calibrate,
    metric_row,
    weekstats,
)

METHODS = (
    'cloglog_GLM',
    'logistic',
    'firth_logistic',
    'elastic_net',
    'GAM',
)

# Fixed specifications: deliberately no model-selection/tuning on the holdout.
ELASTIC_C = 1.0
ELASTIC_L1_RATIO = 0.5
GAM_N_KNOTS = 5
GAM_DEGREE = 3
GAM_C = 1.0


def design_matrix(M, h):
    """Exactly the MG+PCS components, expressed as simple regression predictors."""
    DG, PCS, MG, MCS = M.build('MG+PCS', h)
    log_pop = np.log(np.clip(M.P, 1e-12, None))
    X = np.column_stack([log_pop, MG, PCS]).astype(float)
    names = ['log_population', 'MG', 'PCS']
    return X, names


def _standardize(Xtr, Xte):
    sc = StandardScaler()
    Ztr = sc.fit_transform(Xtr)
    Zte = sc.transform(Xte)
    return Ztr, Zte


def fit_predict_cloglog(Xtr, ytr, Xte):
    Ztr, Zte = _standardize(Xtr, Xte)
    Atr = sm.add_constant(Ztr, has_constant='add')
    Ate = sm.add_constant(Zte, has_constant='add')
    fam = sm.families.Binomial(link=sm.families.links.CLogLog())
    r = sm.GLM(ytr, Atr, family=fam).fit(maxiter=100, disp=0)
    return np.clip(np.asarray(r.predict(Ate), dtype=float), 1e-12, 1-1e-12)


def fit_predict_logistic(Xtr, ytr, Xte):
    Ztr, Zte = _standardize(Xtr, Xte)
    Atr = sm.add_constant(Ztr, has_constant='add')
    Ate = sm.add_constant(Zte, has_constant='add')
    r = sm.GLM(ytr, Atr, family=sm.families.Binomial()).fit(maxiter=100, disp=0)
    return np.clip(np.asarray(r.predict(Ate), dtype=float), 1e-12, 1-1e-12)


def _firth_penloglik(beta, X, y):
    eta = np.clip(X @ beta, -35, 35)
    p = expit(eta)
    w = np.clip(p * (1-p), 1e-12, None)
    info = X.T @ (w[:, None] * X)
    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf
    ll = np.sum(y*np.log(np.clip(p, 1e-15, 1)) + (1-y)*np.log(np.clip(1-p, 1e-15, 1)))
    return float(ll + 0.5*logdet)


def _fit_firth(X, y, max_iter=60, tol=1e-7):
    """Firth logistic regression using the standard adjusted-score iteration."""
    beta = np.zeros(X.shape[1], dtype=float)
    old_obj = _firth_penloglik(beta, X, y)

    for _ in range(max_iter):
        eta = np.clip(X @ beta, -35, 35)
        p = expit(eta)
        w = np.clip(p * (1-p), 1e-12, None)
        info = X.T @ (w[:, None] * X)
        inv_info = np.linalg.pinv(info, rcond=1e-12)

        # diagonal of W^(1/2) X (X'WX)^-1 X' W^(1/2)
        h = w * np.einsum('ij,jk,ik->i', X, inv_info, X, optimize=True)
        adjusted = y - p + h*(0.5 - p)
        score = X.T @ adjusted
        step = inv_info @ score

        if np.max(np.abs(step)) < tol:
            break

        # Step-halving on the Firth penalized likelihood.
        scale = 1.0
        accepted = False
        for _ in range(25):
            cand = beta + scale*step
            obj = _firth_penloglik(cand, X, y)
            if np.isfinite(obj) and obj >= old_obj - 1e-10:
                beta = cand
                old_obj = obj
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            beta = beta + 0.01*step

        if np.max(np.abs(scale*step)) < tol:
            break

    return beta


def fit_predict_firth(Xtr, ytr, Xte):
    Ztr, Zte = _standardize(Xtr, Xte)
    Atr = np.column_stack([np.ones(len(Ztr)), Ztr])
    Ate = np.column_stack([np.ones(len(Zte)), Zte])
    beta = _fit_firth(Atr, ytr)
    return np.clip(expit(np.clip(Ate @ beta, -35, 35)), 1e-12, 1-1e-12)


def fit_predict_elastic(Xtr, ytr, Xte):
    Ztr, Zte = _standardize(Xtr, Xte)
    m = LogisticRegression(
        penalty='elasticnet',
        solver='saga',
        l1_ratio=ELASTIC_L1_RATIO,
        C=ELASTIC_C,
        max_iter=3000,
        tol=1e-6,
        random_state=1,
        n_jobs=1,
    )
    m.fit(Ztr, ytr)
    return np.clip(m.predict_proba(Zte)[:, 1], 1e-12, 1-1e-12)


def fit_predict_gam(Xtr, ytr, Xte):
    """Penalized additive cubic-spline logistic model using sklearn only."""
    # Quantile knots and spline basis are estimated from TRAINING rows only.
    spl = SplineTransformer(
        n_knots=GAM_N_KNOTS,
        degree=GAM_DEGREE,
        knots='quantile',
        include_bias=False,
    )
    Btr = spl.fit_transform(Xtr)
    Bte = spl.transform(Xte)
    sc = StandardScaler()
    Btr = sc.fit_transform(Btr)
    Bte = sc.transform(Bte)

    # Fixed L2 penalty is the smoothing/shrinkage term; not tuned on test data.
    m = LogisticRegression(
        penalty='l2',
        C=GAM_C,
        solver='lbfgs',
        max_iter=3000,
        tol=1e-7,
    )
    m.fit(Btr, ytr)
    return np.clip(m.predict_proba(Bte)[:, 1], 1e-12, 1-1e-12)


PREDICTORS = {
    'cloglog_GLM': fit_predict_cloglog,
    'logistic': fit_predict_logistic,
    'firth_logistic': fit_predict_firth,
    'elastic_net': fit_predict_elastic,
    'GAM': fit_predict_gam,
}


def safe_fit_predict(method, Xtr, ytr, Xte):
    if len(np.unique(ytr)) < 2:
        # No model can estimate discrimination from a one-class training set.
        # Use the observed training rate only as a deterministic fallback.
        p = float(np.mean(ytr)) if len(ytr) else 0.0
        return np.full(len(Xte), np.clip(p, 1e-12, 1-1e-12))
    try:
        return PREDICTORS[method](Xtr, ytr, Xte)
    except Exception as e:
        raise RuntimeError(f'{method} failed: {e}') from e


def rolling_predictions(M, X, scope):
    out = {m: np.full(len(M.tt), np.nan) for m in METHODS}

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

        tr = np.where(M.lab & (M.tt < t0) & trm)[0]
        te = np.where(
            (M.tt >= t0) &
            (M.tt < min(t0 + STEP, M.W)) &
            prm
        )[0]
        if not len(te):
            continue

        Xtr, ytr, Xte = X[tr], M.y[tr], X[te]
        for method in METHODS:
            out[method][te] = safe_fit_predict(method, Xtr, ytr, Xte)

    return out


def spatial_predictions(M, X):
    tr = np.where(M.lab & ~M.reg)[0]
    te = np.where(M.lab & M.reg)[0]
    out = {}
    for method in METHODS:
        p = np.full(len(M.tt), np.nan)
        p[te] = safe_fit_predict(method, X[tr], M.y[tr], X[te])
        out[method] = p
    return out


def paired_vs_reference(M, scores, reference, mask, setting):
    rows = []
    wk = np.unique(M.tt[mask])
    row_by_week = {w: np.where(mask & (M.tt == w))[0] for w in wk}

    for method, score in scores.items():
        if method == 'hazard_MG+PCS':
            continue

        wa = weekstats(M, score, mask)
        wb = weekstats(M, reference, mask)
        n = len(wa)
        idx = np.random.default_rng(7).integers(0, n, (2000, n))
        ev = wa[idx, 2].sum(axis=1)

        for col, metric in ((3, 'top10'), (4, 'top25')):
            da = wa[idx, col].sum(axis=1) / ev
            db = wb[idx, col].sum(axis=1) / ev
            d = da - db
            pt = 100*(wa[:, col].sum()/wa[:, 2].sum() - wb[:, col].sum()/wb[:, 2].sum())
            rows.append(dict(
                setting=setting,
                method=method,
                reference='hazard_MG+PCS',
                metric=metric,
                diff=pt,
                lo=100*np.percentile(d, 2.5),
                hi=100*np.percentile(d, 97.5),
                P_method_better=float((d > 0).mean()),
            ))

        ok = mask & np.isfinite(score) & np.isfinite(reference)
        ia = np.where(ok)[0]
        pt = roc_auc_score(M.y[ia], score[ia]) - roc_auc_score(M.y[ia], reference[ia])

        rng = np.random.default_rng(3)
        dauc = []
        for _ in range(300):
            sampled = rng.choice(wk, len(wk), replace=True)
            ix = np.concatenate([row_by_week[w] for w in sampled])
            ix = ix[np.isfinite(score[ix]) & np.isfinite(reference[ix])]
            if M.y[ix].sum() > 0 and M.y[ix].sum() < len(ix):
                dauc.append(
                    roc_auc_score(M.y[ix], score[ix])
                    - roc_auc_score(M.y[ix], reference[ix])
                )
        rows.append(dict(
            setting=setting,
            method=method,
            reference='hazard_MG+PCS',
            metric='AUC',
            diff=pt,
            lo=np.percentile(dauc, 2.5),
            hi=np.percentile(dauc, 97.5),
            P_method_better=float((np.asarray(dauc) > 0).mean()),
        ))

    return rows


def main(tag):
    t0 = time.time()
    outdir = ROOT / tag
    prior_file = outdir / 'results_2x2_pharmacy.pkl'
    if not prior_file.exists():
        raise FileNotFoundError(
            f'Missing {prior_file}. Run the corrected pharmacy 2x2 first:\n'
            f'  %run code/mobility_2x2_pharmacy.py {tag}'
        )

    prior = pd.read_pickle(prior_file)
    if 'MG+PCS' not in prior['best'] or 'MG+PCS' not in prior['best_spatial']:
        raise RuntimeError('results_2x2_pharmacy.pkl does not contain MG+PCS definitions.')

    h_primary = prior['best']['MG+PCS'][0]
    h_spatial = prior['best_spatial']['MG+PCS'][0]

    print('INPUT AUDIT:')
    print('  Predictor set: population + MG + PCS only')
    print('  MG: normalized general-mobility gravity from corrected 2x2')
    print('  PCS: boss synthetic population/distance care-seeking')
    print('  Static social predictors: OFF')
    print('  MCS: OFF')
    print('  Alternative estimators: cloglog GLM, logistic, Firth logistic, elastic net, GAM')
    print('  Unapproved proxy substitutions: NONE')
    print(f'  Primary MG+PCS lock: {h_primary}')
    print(f'  Spatial MG+PCS lock: {h_spatial}\n', flush=True)

    M = Panel(tag)
    X_primary, feature_names = design_matrix(M, h_primary)
    X_spatial, _ = design_matrix(M, h_spatial)

    print(
        'panel', tag, M.n, M.W,
        'rows', len(M.tt),
        'events', int(M.y[M.lab].sum()),
        'focal events', int(M.y[M.lab & M.reg].sum()),
        flush=True
    )

    # Rolling alternatives.
    roll = {}
    for scope in ('pooled', 'focal', 'oor'):
        raw = rolling_predictions(M, X_primary, scope)
        cal = {m: calibrate(M, p) for m, p in raw.items()}
        roll[scope] = {'raw': raw, 'cal': cal}
        print('scope', scope, 'done', round(time.time()-t0), 's', flush=True)

    # Spatial alternatives use the structural MG+PCS lock selected without focal states.
    spatial = spatial_predictions(M, X_spatial)
    print('spatial holdout done', round(time.time()-t0), 's', flush=True)

    # Existing custom hazard benchmark from the corrected 2x2 -- not reconstructed.
    hazard_roll = {
        scope: prior['res'][scope]['cal']['MG+PCS']
        for scope in ('pooled', 'focal', 'oor')
    }
    hazard_spatial = prior['spatial_scores']['MG+PCS']

    hold = M.lab & (M.tt >= HOLD)
    val = M.lab & (M.tt >= TS) & (M.tt < HOLD)
    focal_all = M.lab & M.reg
    focal_val = val & M.reg

    settings = [
        ('Nationwide forward holdout wk45+', hold, 'pooled'),
        ('Nationwide validation wk8-44', val, 'pooled'),
        ('TX/NM/KS wk8-44: trained on all states', focal_val, 'pooled'),
        ('TX/NM/KS wk8-44: trained on TX/NM/KS only', focal_val, 'focal'),
        ('TX/NM/KS wk8-44: rolling train on other states', focal_val, 'oor'),
    ]

    rows = []
    for setting, mask, scope in settings:
        rows.append(metric_row(M, hazard_roll[scope], mask, setting, 'hazard_MG+PCS'))
        for method in METHODS:
            rows.append(metric_row(M, roll[scope]['cal'][method], mask, setting, method))

    spatial_setting = 'Spatial holdout TX/NM/KS: trained on other states'
    rows.append(metric_row(M, hazard_spatial, focal_all, spatial_setting, 'hazard_MG+PCS'))
    for method in METHODS:
        rows.append(metric_row(M, spatial[method], focal_all, spatial_setting, method))

    T = pd.DataFrame(rows)
    T.to_csv(outdir / 'estimator_compare_mg_pcs_table.csv', index=False)

    # Paired differences versus the existing hazard model for the three headline settings.
    paired = []
    headline_defs = [
        ('Nationwide forward holdout wk45+', hold,
         {'hazard_MG+PCS': hazard_roll['pooled'], **roll['pooled']['cal']}),
        ('Nationwide validation wk8-44', val,
         {'hazard_MG+PCS': hazard_roll['pooled'], **roll['pooled']['cal']}),
        (spatial_setting, focal_all,
         {'hazard_MG+PCS': hazard_spatial, **spatial}),
    ]
    for setting, mask, scores in headline_defs:
        paired += paired_vs_reference(
            M, scores, scores['hazard_MG+PCS'], mask, setting
        )
    P = pd.DataFrame(paired)
    P.to_csv(outdir / 'estimator_compare_mg_pcs_paired_vs_hazard.csv', index=False)

    result = dict(
        feature_names=feature_names,
        primary_lock=h_primary,
        spatial_lock=h_spatial,
        methods=METHODS,
        rolling=roll,
        spatial=spatial,
        hazard_reference=dict(rolling=hazard_roll, spatial=hazard_spatial),
        tt=M.tt, ii=M.ii, y=M.y, lab=M.lab, reg=M.reg,
    )
    pd.to_pickle(result, outdir / 'estimator_compare_mg_pcs_predictions.pkl')

    metadata = f"""ESTIMATOR COMPARISON: FIXED MG+PCS PREDICTOR SET

Predictors supplied to alternative estimators:
  - log population
  - MG exposure
  - PCS exposure

MG+PCS primary structural lock:
  {h_primary}

MG+PCS spatial structural lock:
  {h_spatial}

Methods:
  hazard_MG+PCS  = existing custom hazard model from corrected 2x2 (reference)
  cloglog_GLM    = Binomial GLM, complementary-log-log link
  logistic       = ordinary Binomial logit GLM
  firth_logistic = Firth bias-reduced logistic regression
  elastic_net    = logistic elastic net, C={ELASTIC_C}, l1_ratio={ELASTIC_L1_RATIO}
  GAM            = additive cubic-spline logistic model, {GAM_N_KNOTS} knots/feature, degree={GAM_DEGREE}, C={GAM_C}

All preprocessing is fitted within each training window. No holdout-driven tuning is performed.
Social predictors and MCS are OFF.
"""
    (outdir / 'estimator_compare_mg_pcs_metadata.txt').write_text(metadata, encoding='utf-8')

    pd.set_option('display.width', 220)
    pd.set_option('display.max_columns', 20)
    headline = T[T.setting.isin([
        'Nationwide forward holdout wk45+',
        'Nationwide validation wk8-44',
        spatial_setting,
    ])].copy()

    print('\n=== ESTIMATOR COMPARISON: FIXED MG+PCS ===')
    print(headline[[
        'setting', 'model', 'events', 'AUC',
        'top10', 'top10_lo', 'top10_hi',
        'top25', 'top25_lo', 'top25_hi'
    ]].round(3).to_string(index=False))

    print('\n=== PAIRED DIFFERENCES VS EXISTING HAZARD MG+PCS ===')
    print(P.round(3).to_string(index=False))

    print(f'\nSaved to: {outdir}')
    print(' - estimator_compare_mg_pcs_table.csv')
    print(' - estimator_compare_mg_pcs_paired_vs_hazard.csv')
    print(' - estimator_compare_mg_pcs_predictions.pkl')
    print(' - estimator_compare_mg_pcs_metadata.txt')
    print('runtime', round(time.time()-t0), 's')


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'ks_latest'
    main(tag)
