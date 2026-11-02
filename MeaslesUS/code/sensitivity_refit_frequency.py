"""Sensitivity analysis: weekly vs every-four-weeks coefficient refitting.

Drop this file in <MeaslesUS>/code/ alongside model.py and
mobility_2x2_pharmacy.py. Run from the MeaslesUS project root:

    %run code/sensitivity_refit_frequency.py ks_latest
    %run code/sensitivity_refit_frequency.py ks_latest --engine corrected2x2 --model MG+PCS

Or on the command line:

    python code/sensitivity_refit_frequency.py ks_latest --engine boss --model V2

The primary comparison holds EVERYTHING fixed except the interval between
coefficient refits. Both arms have:
    - the same expanding training set at their respective fitting origins;
    - the same week-specific outbreak/exposure predictors (updated weekly);
    - the same panel, risk sets, targets and model functional form;
    - the same LOCKED structural hyperparameters selected on weeks 0--44;
    - the same fixed 4-week recalibration UPDATE SCHEDULE, independently
      estimated from each arm's earlier out-of-sample predictions;
    - the same evaluation weeks, event labels, and tie-breaking keys.

The primary test is weeks 45 onward. Weeks 8--44 overlap structural-
hyperparameter selection and are EXPLORATORY ONLY. The focal TX/NM/KS
forward subset has very few events, so it is not treated as a main test.

The 4-week arm replicates the legacy block design: fit at t=8,12,16,...;
forecast each of the four weeks using those fixed coefficients, while
features for each forecast week still update. The 1-week arm fits at
8,9,10,... using all labeled weeks before the forecast week. No model
is ever fitted on its own forecast week's label.

This analysis is NOT a moving fixed-size training window; both training
windows expand. Nor is it an evaluation of retuning hyperparameters weekly.

Input requirements:
  boss engine: <tag>/c.pkl, cw.npy, D.npy, ends.pkl, and preferably
               <tag>/results.pkl (for the exact previously selected h).
  corrected2x2 engine: panel files PLUS general mobility and pharmacy OD files,
               and preferably <tag>/results_2x2_pharmacy.pkl.

If a saved results file is absent, the script RETUNES from weeks <45 using
only the corresponding engine's original tuning routine. No files are
modified outside the new output folder.

Outputs in <tag>/refit_frequency_<engine>_<model>/:
  metrics.csv                     point estimates for both refitting cadences
  paired_differences.csv          paired week-bootstrap contrasts: weekly minus 4-week
  week_level.csv                  matched weekly captures/within-week c-indices
  predictions.pkl                 row-level predictions and panel IDs
  parameter_updates.csv          fitted parameters by origin and cadence
  methodology.txt                 fixed design/selected parameters/coverage details

Top-k capture is within each contemporaneous weekly risk set. Risk-set
c-index compares event/non-event counties *within the same week*; pooled
row-level AUC is reported separately to prevent confusion between metrics.
The bootstrap resamples complete weeks, identically for both arms, and
includes zero-event weeks. CIs reflect within-outbreak week-to-week
variability, not external-outbreak generalization or model uncertainty.

Required: numpy, pandas, scipy, scikit-learn.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def load_engine(engine):
    if engine == 'boss':
        import model as m
    elif engine == 'corrected2x2':
        import mobility_2x2_pharmacy as m
    else:
        raise ValueError(f'Unsupported engine: {engine}')
    return m


def obtain_best(m, M, tag, engine, model, reuse=True):
    cache = ROOT / tag / (
        'results.pkl' if engine == 'boss' else 'results_2x2_pharmacy.pkl'
    )
    if reuse and cache.exists():
        r = pd.read_pickle(cache)
        if 'best' not in r or model not in r['best']:
            raise KeyError(f'{cache} lacks best[{model}]. Check model/engine.')
        return r['best'][model], 'cached ' + str(cache), r

    print('No cached reference hyperparameters requested/available: tuning on weeks <45.', flush=True)
    if engine == 'boss':
        best = m.tune(M, log=lambda msg: print(msg, flush=True))
    else:
        best = m.tune_factorial_locked(M)
    return best[model], 'retuned on weeks <45', None


def predict_cadence(m, M, engine, model, h, theta0, cadence, scope='pooled'):
    """Actual out-of-time fits and weekly predictions. Do NOT use future weeks."""
    W = int(M.W)
    tt = M.tt
    if scope != 'pooled':
        raise ValueError('Primary analysis supports pooled fitting only.')

    # Build the predictor series once and reuse it across refitting origins.
    if engine == 'boss':
        S, C, _ = M.build(*h)
        var = m.VAR[model]

        def do_fit(rows, prior):
            return m.fit(M, rows, S, C, var, x0=prior)

        def make_predictions(rows, theta):
            lamb = m.lam(theta, S[rows], C[rows], M.P[rows],
                         M.xnc[rows], M.xpl[rows])
            return -np.expm1(-lamb)
    else:
        DG, PCS, MG, MCS = M.build(model, h)

        # Keep the source implementation of the model and optimizer.
        # Its fit() reconstructs these same features internally. Preds below
        # use the once-built arrays for speed and exact consistency.
        def do_fit(rows, prior):
            return m.fit(M, rows, model, h, x0=prior)

        def make_predictions(rows, theta):
            lamb = m.hazard(theta, DG[rows], PCS[rows], MG[rows],
                            MCS[rows], M.P[rows])
            return -np.expm1(-lamb)

    pred = np.full(len(tt), np.nan, dtype=float)
    last_refit = np.full(len(tt), -1, dtype=np.int16)
    theta = np.asarray(theta0, dtype=float).copy()
    params = []
    start = int(m.TS)
    for t0 in range(start, W, cadence):
        train = np.where(M.lab & (tt < t0))[0]
        test = np.where((tt >= t0) & (tt < min(W, t0 + cadence)))[0]
        if not len(train) or not len(test):
            continue
        if np.any(tt[train] >= t0) or np.any(tt[test] < t0):
            raise AssertionError('Training window includes forecast information.')
        theta, objective = do_fit(train, theta)
        if not np.all(np.isfinite(theta)) or not np.isfinite(objective):
            raise RuntimeError(f'Fit returned invalid parameters at t={t0}, cadence={cadence}')
        p = make_predictions(test, theta)
        if not np.all(np.isfinite(p)):
            raise RuntimeError(f'Nonfinite predictions at origin t={t0}')
        if (p < 0).any() or (p > 1).any():
            raise RuntimeError(f'Prediction outside [0,1] at origin t={t0}')
        pred[test] = p
        last_refit[test] = t0
        params.append(dict(cadence=cadence, origin=t0, n_train=len(train),
                           n_events=int(np.sum(M.y[train])),
                           objective=float(objective),
                           **{f'theta_{i}':float(x) for i,x in enumerate(theta)}))
        if t0 == start or t0 % 12 == 0:
            print(f'  {cadence}-week arm, refit at {t0}, training events {int(M.y[train].sum())}', flush=True)
    return pred, last_refit, pd.DataFrame(params)


def calibration_four_week_schedule(m, M, p):
    """Uses source's original four-week scaling algorithm for BOTH arms.

    It uses only earlier scored weeks, and the *same 4-week update dates* for
    both arms. Each arm estimates its own scale from its own predictions.
    """
    if int(m.STEP) != 4:
        raise ValueError('Source STEP must be 4 for this controlled comparison.')
    return m.calibrate(M, p)


def week_components(M, score, mask):
    """One record for every scored week, including zero-event weeks."""
    accepted = mask & np.isfinite(score)
    rows = []
    for w in np.unique(M.tt[accepted]):
        k = np.flatnonzero(accepted & (M.tt == w))
        y = M.y[k]
        s = score[k]
        if len(k) == 0:
            continue
        order = np.lexsort((M.rnd[k], -s))
        n = len(k)
        events = int(y.sum())
        nonevents = n - events
        r10 = max(1, int(np.ceil(.10 * n)))
        r25 = max(1, int(np.ceil(.25 * n)))
        pairs = events * nonevents
        c = roc_auc_score(y, s) if pairs else np.nan
        # Clipping is for numerical stability only; does not affect ranking.
        q = np.clip(s, 1e-12, 1 - 1e-12)
        losses = -(y * np.log(q) + (1 - y) * np.log1p(-q))
        rows.append(dict(week=int(w), n_counties=n, events=events,
                         hit10=int(y[order[:r10]].sum()),
                         hit25=int(y[order[:r25]].sum()),
                         comparable_pairs=pairs,
                         concordant_pairs=(c * pairs if pairs else 0.0),
                         logloss_sum=float(losses.sum()),
                         brier_sum=float(np.sum((s-y)**2)),
                         expected_events=float(s.sum())))
    return pd.DataFrame(rows)


def summarize(M, score, mask, w):
    if w.empty or w.events.sum() == 0:
        return None
    good = mask & np.isfinite(score)
    y = M.y[good]
    p = score[good]
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        auc = np.nan
    else:
        auc = roc_auc_score(y,p)
    pairs = w.comparable_pairs.sum()
    return dict(weeks=int(len(w)), events=int(w.events.sum()),
                at_risk_county_weeks=int(w.n_counties.sum()),
                capture10=float(w.hit10.sum()/w.events.sum()),
                capture25=float(w.hit25.sum()/w.events.sum()),
                within_week_c=float(w.concordant_pairs.sum()/pairs) if pairs else np.nan,
                pooled_auc=float(auc),
                logloss=float(w.logloss_sum.sum()/w.n_counties.sum()),
                brier=float(w.brier_sum.sum()/w.n_counties.sum()),
                expected_over_observed=float(w.expected_events.sum()/w.events.sum()))


BOOT_METRICS = {
    'capture10': ('hit10', 'events'),
    'capture25': ('hit25', 'events'),
    'within_week_c': ('concordant_pairs', 'comparable_pairs'),
    'logloss': ('logloss_sum', 'n_counties'),
    'brier': ('brier_sum', 'n_counties'),
    'expected_over_observed': ('expected_events', 'events'),
}


def paired_bootstrap(ww, wf, reps, seed):
    """Paired week-resampling. Each metric is the difference in pooled ratios.

    Works on identical weeks in the same order, preserving within-week
    dependence and original weekly denominators.
    """
    if not np.array_equal(ww.week.to_numpy(), wf.week.to_numpy()):
        raise AssertionError('The two cadences must be scored on identical weeks.')
    if not np.array_equal(ww.events.to_numpy(), wf.events.to_numpy()):
        raise AssertionError('The two cadences must have identical labels.')
    if not np.array_equal(ww.n_counties.to_numpy(), wf.n_counties.to_numpy()):
        raise AssertionError('The two cadences must have identical risk sets.')

    B = int(reps)
    n = len(ww)
    if B < 1 or n < 1:
        raise ValueError('Bootstrap needs positive repetitions and weeks.')
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n, size=(B, n))
    answer = []
    for metric, (numerator, denominator) in BOOT_METRICS.items():
        a, b = wf[numerator].to_numpy(float), ww[numerator].to_numpy(float)
        den_a = wf[denominator].to_numpy(float)
        den_b = ww[denominator].to_numpy(float)
        if not np.allclose(den_a,den_b):
            raise AssertionError(f'Unmatched denominators for {metric}')
        denom = den_a.sum()
        pt = (a.sum()-b.sum())/denom if denom > 0 else np.nan
        d = den_a[pick].sum(axis=1)
        diff = np.divide(a[pick].sum(axis=1)-b[pick].sum(axis=1), d,
                         out=np.full(B,np.nan), where=d>0)
        valid = diff[np.isfinite(diff)]
        scale = 100.0 if metric.startswith('capture') else 1.0
        unit = 'percentage points' if metric.startswith('capture') else (
            'c-index points' if metric == 'within_week_c' else
            'per-county-week loss' if metric in ('logloss','brier') else
            'expected/observed ratio'
        )
        answer.append(dict(metric=metric, weekly_minus_four_week=scale*pt,
                           ci_lower=scale*np.percentile(valid,2.5) if len(valid) else np.nan,
                           ci_upper=scale*np.percentile(valid,97.5) if len(valid) else np.nan,
                           n_valid_bootstrap=int(len(valid)),
                           metric_units=unit))
    return pd.DataFrame(answer)


def report_for_period(M, predictions, mask, period, reps, seed):
    metrics = []
    weekly = []
    paired = []
    for scale in ('raw', 'cal'):
        components = {}
        for cadence in (4, 1):
            p = predictions[cadence][scale]
            w = week_components(M,p,mask)
            components[cadence] = w
            s = summarize(M,p,mask,w)
            if s is None:
                continue
            metrics.append(dict(period=period, calibration=scale,
                                refit_every_weeks=cadence, **s))
            tmp = w.copy()
            tmp['period'] = period
            tmp['calibration'] = scale
            tmp['refit_every_weeks'] = cadence
            weekly.append(tmp)
        if all(k in components for k in (1,4)) and not components[1].empty:
            pp = paired_bootstrap(components[4], components[1], reps, seed)
            pp.insert(0,'period',period)
            pp.insert(1,'calibration',scale)
            paired.append(pp)
    return (pd.DataFrame(metrics),
            pd.concat(weekly,ignore_index=True) if weekly else pd.DataFrame(),
            pd.concat(paired,ignore_index=True) if paired else pd.DataFrame())


def check_reference_score(reference, M, model, original_four_week, start_week):
    if reference is None or 'res' not in reference:
        return 'No saved reference forecasts to compare.'
    try:
        old = np.asarray(reference['res']['pooled']['raw'][model], float)
    except (KeyError, TypeError):
        return 'Cached results do not have the four-week pooled/raw benchmark.'
    mask = M.lab & (M.tt >= start_week) & np.isfinite(old) & np.isfinite(original_four_week)
    if not mask.any():
        return 'No comparable saved reference predictions.'
    delta = np.abs(old[mask]-original_four_week[mask])
    return (f'Four-week reproducibility against existing pooled raw predictions: '
            f'{mask.sum()} rows; max absolute difference={np.max(delta):.8g}; '
            f'mean absolute difference={np.mean(delta):.8g}. '
            'If non-negligible, check numeric convergence / source version before interpretation.')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
         formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tag', nargs='?', default='ks_latest',
                    help='Existing county panel subfolder in the MeaslesUS root.')
    ap.add_argument('--engine', choices=('boss','corrected2x2'), default='boss',
                    help='boss: original V2; corrected2x2: MG+PCS corrected mobility experiment')
    ap.add_argument('--model', default=None,
                    help='Defaults: V2 for boss, MG+PCS for corrected2x2')
    ap.add_argument('--bootstrap', type=int, default=2000,
                    help='Paired week-resampling repetitions (default 2000).')
    ap.add_argument('--seed', type=int, default=20261011)
    ap.add_argument('--force-retune', action='store_true',
                    help='Ignore prior results file and retune on original weeks <45.')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    tstart = time.time()
    m = load_engine(args.engine)
    args.model = args.model or ('V2' if args.engine == 'boss' else 'MG+PCS')
    allowed = m.VAR if args.engine == 'boss' else m.MODELS
    if args.model not in allowed:
        raise ValueError(f'{args.model} is unavailable for {args.engine}; choices {list(allowed)}')
    if args.bootstrap < 1:
        raise ValueError('--bootstrap must be >=1')

    pdir = ROOT / args.tag
    needed = [pdir / n for n in ('c.pkl','cw.npy','D.npy','ends.pkl')]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError('Missing panel files: '+', '.join(missing)+
                                '. Uploading the Python scripts alone is insufficient to run the full analysis.')
    print('Loading existing panel and fixed exposure inputs...', flush=True)
    M = m.Panel(args.tag)
    htheta, provenance, cache = obtain_best(m,M,args.tag,args.engine,args.model,
                                           reuse=not args.force_retune)
    h,theta0 = htheta
    print('MODEL:', args.engine, args.model)
    print('STRUCTURAL HYPERPARAMETERS LOCKED:', h, '\nsource:', provenance, flush=True)
    predictions, origins, params = {}, {}, []
    for step in (4,1):
        print(f'Running {step}-week coefficient refits...', flush=True)
        raw, origin, hist = predict_cadence(m,M,args.engine,args.model,h,theta0,step)
        cal = calibration_four_week_schedule(m,M,raw)
        predictions[step] = {'raw':raw,'cal':cal}
        origins[step] = origin
        params.append(hist)

    head = M.lab & (M.tt >= int(m.HOLD))
    # Label validation as exploratory: h was chosen using its outcomes.
    exploratory = M.lab & (M.tt >= int(m.TS)) & (M.tt < int(m.HOLD))
    out = pdir / f'refit_frequency_{args.engine}_{args.model.replace("+","_")}'
    out.mkdir(parents=True,exist_ok=True)

    MM, WW, PP = [], [], []
    for name, mk in [('forward_holdout_week45_plus',head),
                     ('preholdout_exploratory_week8_44',exploratory)]:
        mt, wk, pdiff = report_for_period(M,predictions,mk,name,args.bootstrap,args.seed)
        MM.append(mt); WW.append(wk); PP.append(pdiff)
    metrics = pd.concat(MM,ignore_index=True)
    weeks = pd.concat(WW,ignore_index=True)
    pairs = pd.concat(PP,ignore_index=True)
    params_df = pd.concat(params,ignore_index=True)
    metrics.to_csv(out/'metrics.csv',index=False,float_format='%.9g')
    weeks.to_csv(out/'week_level.csv',index=False,float_format='%.9g')
    pairs.to_csv(out/'paired_differences.csv',index=False,float_format='%.9g')
    params_df.to_csv(out/'parameter_updates.csv',index=False,float_format='%.9g')
    pd.to_pickle(dict(engine=args.engine,model=args.model,tag=args.tag,
                      hyperparameters=h,parameter_source=provenance,
                      tt=M.tt,ii=M.ii,y=M.y,lab=M.lab,reg=M.reg,
                      predictions=predictions,refit_origin=origins),
                 out/'predictions.pkl')
    replication = check_reference_score(cache,M,args.model,predictions[4]['raw'],int(m.HOLD))
    text = '\n'.join([
        'WEEKLY VS FOUR-WEEK COEFFICIENT REFITTING SENSITIVITY',
        f'engine={args.engine} model={args.model} panel={args.tag}',
        f'total labeled events={int(M.y[M.lab].sum())}, total weeks={int(M.W)}',
        f'panel rows={len(M.tt)}, holdout events={int(M.y[head].sum())}',
        f'locked structural hyperparameters={repr(h)}',
        f'parameter selection: {provenance}',
        'Same weekly dynamic features, same loss/function/form, same outcome and risk set.',
        'Both start refitting at week 8. Four-week origins 8,12,16,...; weekly origins 8,9,10,...',
        'Four-week arm updates week-specific exposure each forecast week, but not fitted coefficients.',
        'Same 4-week CALIBRATION update schedule for both arms; each arm learns a separate past-only scale.',
        'Primary comparison: all included states, weeks >=45.',
        'Early weeks 8--44 are exploratory, NOT an external/temporal holdout.',
        'Spatial holdout omitted: it trains on later dates and cannot evaluate weekly versus four-week temporal refitting.',
        'Within-week c-index and pooled AUC are DISTINCT; do not compare them directly.',
        'All CIs use identical paired week resamples; differences are weekly minus four-week.',
        'Week-bootstrap CIs reflect this outbreak rather than transportability to other outbreaks.',
        'Bootstrap replicates: '+str(args.bootstrap),
        'Raw predictions use NO recalibration; cal uses original 4-week historical hazard scaling.',
        'No external data were downloaded or changed by this analysis.',
        replication,
        f'script runtime_seconds={time.time()-tstart:.1f}',
    ])
    (out/'methodology.txt').write_text(text+'\n',encoding='utf-8')

    print('\n=== HOLDOUT: PRIMARY METRICS ===', flush=True)
    print(metrics[metrics.period=='forward_holdout_week45_plus'].round(5).to_string(index=False))
    print('\n=== WEEKLY MINUS 4-WEEK: PAIRED BOOTSTRAP, HOLDOUT ===', flush=True)
    print(pairs[pairs.period=='forward_holdout_week45_plus'].round(5).to_string(index=False))
    print('\n'+replication)
    print(f'\nSaved six outputs in: {out}',flush=True)
    return metrics,pairs


if __name__ == '__main__':
    main()
