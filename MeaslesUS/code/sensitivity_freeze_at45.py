"""Sensitivity analysis: freeze fitted coefficients at week 45 vs refit every 4 or 1 weeks.

Put next to BOTH model.py and the previously provided sensitivity_refit_frequency.py:
    <MeaslesUS>/code/sensitivity_freeze_at45.py

From the MeaslesUS project root, Spyder/IPython:
    %run code/sensitivity_freeze_at45.py ks_latest
    %run code/sensitivity_freeze_at45.py ks_latest --engine corrected2x2 --model MG+PCS

Or run using standard Python:
    python code/sensitivity_freeze_at45.py ks_latest

HOLDOUT DESIGN (primary weeks 45...91):
  FROZEN:   fit exactly ONCE on weeks 0...44, then freeze all coefficient
            estimates for predictions in weeks >=45.
  FOUR:     existing expanding-history fits at 8, 12, 16, ..., 44, 48, ...;
            a block keeps the fitted coefficients for four prediction weeks.
  WEEKLY:   expanding-history fits at 8, 9, 10, ..., 45, 46, ...

All three arms use the SAME locked structural hyperparameters and the SAME
weekly updated case-based exposures and risk sets. Only coefficient updating
changes. Frozen model is fitted using information from weeks <45 ONLY and is
never refitted after week 45.

The main comparison uses RAW probabilities (NO probability recalibration).
A SECONDARY, separately labeled analysis uses the same rolling 4-week
probability recalibration schedule for all three arms. For the frozen arm, the
prior-to-week-45 predictions are inherited from the FOUR arm for calibration
warm-up; after week 45 the raw scores come from the frozen fit. Calibrated
probabilities can change over time, even though the coefficients stay frozen.

For comparability, this script reuses the previous script's saved 4-week and
1-week predictions if present, with panel and hyperparameter identity checks.
Use --no-reuse-previous to force regeneration. The old output folder is NOT
modified. If no previous output exists, both schedules are recomputed.

CAVEATS:
- The frozen fit starts at origin 45; the FOUR arm last refitted at origin
  44 and does not refit again until 48. The same training data size at week
  45 is not imposed; this matches the two operational procedures requested.
- Structural hyperparameters have been chosen using weeks <45, so this
  comparison evaluates a holdout for parameter refitting, not external
  validation of the whole development process.
- Tests are within one outbreak panel. Bootstrap confidence intervals resample
  entire prediction weeks; they do not measure generalizability to new outbreaks.
- Cross-week (pooled) AUC differs from the within-week c-index. Only the latter
  measures within-week event / non-event discrimination.

OUTPUTS (new folder <tag>/refit_three_way_<engine>_<model>/):
  metrics.csv              metrics for all arms (RAW and recalibrated)
  paired_differences.csv   paired week bootstrap, 3 comparisons x 2 calibration modes
  week_level.csv           weekly rankings and losses for each arm
  parameter_updates.csv    fitting history incl. the one frozen fit
  predictions.pkl          predictions and risk-set indices
  methodology.txt          audit details and comparability checks

Requires numpy, pandas, scipy, scikit-learn and the earlier supplied
sensitivity_refit_frequency.py next to this script.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from sensitivity_refit_frequency import (
    load_engine, obtain_best, predict_cadence, calibration_four_week_schedule,
    week_components, summarize, paired_bootstrap, check_reference_score,
)

HOLD_START = 45
ARMS = ('frozen_at45', 'refit_every4', 'refit_weekly')
CONTRASTS = (
    ('refit_every4', 'frozen_at45', 'every4_minus_frozen'),
    ('refit_weekly', 'frozen_at45', 'weekly_minus_frozen'),
    ('refit_weekly', 'refit_every4', 'weekly_minus_every4'),
)


def _same_parameter_grid(a, b):
    """Compare literal selected structural hyperparameters, not fitted coefficients."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_same_parameter_grid(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    try:
        return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-12))
    except (TypeError, ValueError):
        return a == b


def maybe_load_previous(pdir, m, M, engine, model, h, no_reuse):
    """Only reuse if saved predictions apply to exactly this panel and model."""
    previous = pdir / f'refit_frequency_{engine}_{model.replace("+", "_")}'
    predfile = previous / 'predictions.pkl'
    if no_reuse or not predfile.exists():
        return None, None, f'No reuse: {predfile} missing or disabled.'
    old = pd.read_pickle(predfile)
    if old.get('engine') != engine or old.get('model') != model or old.get('tag') != pdir.name:
        raise ValueError('Earlier predictions exist but the engine/model/tag differs. '
                         'Use --no-reuse-previous to recompute.')
    if not _same_parameter_grid(old.get('hyperparameters'), h):
        raise ValueError('Earlier structural hyperparameters differ from current reference. '
                         'Use --no-reuse-previous to recompute.')
    for attr in ('tt', 'ii', 'y', 'lab', 'reg'):
        if attr not in old or not np.array_equal(np.asarray(old[attr]), np.asarray(getattr(M,attr))):
            raise ValueError(f'Earlier predictions have a different panel field {attr}. '
                             'Use --no-reuse-previous to recompute.')
    if 'predictions' not in old or any(step not in old['predictions'] for step in (4,1)):
        raise ValueError('Earlier predictions file lacks 4-week or weekly arm.')
    result = {}
    for step in (4,1):
        result[step] = {}
        for scale in ('raw','cal'):
            a = np.asarray(old['predictions'][step][scale],dtype=float)
            if len(a) != len(M.tt):
                raise ValueError('Earlier prediction length differs; use --no-reuse-previous.')
            result[step][scale] = a
    hist_file = previous / 'parameter_updates.csv'
    history = pd.read_csv(hist_file) if hist_file.exists() else pd.DataFrame()
    message = ('Reused previously validated 4-week and 1-week predictions from '
               + str(predfile) + '. (If input feature files changed, rerun with '
               '--no-reuse-previous.)')
    return result, history, message


def frozen_at45(m, M, engine, model, h, theta0, fourweek_raw):
    """Fit on <45 once, forecast all >=45 with fixed coefficients.

    The pre-holdout 4-week prediction history is needed solely for the
    separately labeled probability recalibration sensitivity.
    """
    wstart = int(m.HOLD)
    if wstart != HOLD_START:
        raise ValueError('Expected original HOLD = 45; update the design explicitly if changed.')
    train = np.flatnonzero(M.lab & (M.tt < wstart))
    test = np.flatnonzero(M.lab & (M.tt >= wstart))
    if len(train) == 0 or len(test) == 0:
        raise ValueError('No fitting data or held-out observations at week 45.')
    if M.tt[train].max() >= wstart or M.tt[test].min() < wstart:
        raise AssertionError('Temporal split at week 45 was not respected.')

    if engine == 'boss':
        S,C,_ = M.build(*h)
        th, objective = m.fit(M,train,S,C,m.VAR[model],x0=np.asarray(theta0,dtype=float))
        rate = m.lam(th,S[test],C[test],M.P[test],M.xnc[test],M.xpl[test])
    else:
        th, objective = m.fit(M,train,model,h,x0=np.asarray(theta0,dtype=float))
        DG,PCS,MG,MCS = M.build(model,h)
        rate = m.hazard(th,DG[test],PCS[test],MG[test],MCS[test],M.P[test])
    if not np.all(np.isfinite(th)) or not np.isfinite(objective):
        raise RuntimeError('Frozen fit failed to produce finite estimates.')
    if not np.all(np.isfinite(rate)) or (rate < 0).any():
        raise RuntimeError('Frozen exposure/hazard computation produced invalid values.')

    out = np.asarray(fourweek_raw,dtype=float).copy()
    out[test] = -np.expm1(-rate)
    if not np.all(np.isfinite(out[test])) or np.any((out[test]<0)|(out[test]>1)):
        raise RuntimeError('Frozen probabilities must be finite and in [0,1].')
    fit_row = dict(arm='frozen_at45',cadence='frozen',origin=wstart,
                   n_train=int(len(train)),n_events=int(M.y[train].sum()),
                   objective=float(objective),
                   **{f'theta_{i}':float(x) for i,x in enumerate(th)})
    return out, pd.DataFrame([fit_row])


def get_histories_and_preds(m,M,engine,model,h,theta0,pdir,no_reuse):
    cached, history, info = maybe_load_previous(pdir,m,M,engine,model,h,no_reuse)
    if cached is not None:
        print(info,flush=True)
        if history is not None and not history.empty:
            history = history.assign(arm=history.cadence.map({4:'refit_every4',1:'refit_weekly'}))
        return cached, history, info
    print(info,flush=True)
    predictions, histories = {}, []
    for step in (4,1):
        print(f'Running expanding training: coefficient refit every {step} week(s)',flush=True)
        raw,_,hist = predict_cadence(m,M,engine,model,h,theta0,step)
        cal = calibration_four_week_schedule(m,M,raw)
        predictions[step] = dict(raw=raw,cal=cal)
        histories.append(hist.assign(arm={4:'refit_every4',1:'refit_weekly'}[step]))
    return predictions,pd.concat(histories,ignore_index=True), 'Recomputed both refitting cadences.'


def collect_metrics(M,predictions,mask):
    rows,weekly = [],[]
    pieces = {}
    for scale in ('raw','cal'):
        pieces[scale] = {}
        for arm in ARMS:
            score = predictions[arm][scale]
            week = week_components(M,score,mask)
            pieces[scale][arm] = week
            result = summarize(M,score,mask,week)
            if result is None:
                raise ValueError(f'Cannot summarize {arm} {scale}: no held-out events.')
            rows.append(dict(period='forward_holdout_week45_plus',
                             calibration=scale,arm=arm,**result))
            w = week.copy()
            w.insert(0,'arm',arm)
            w.insert(0,'calibration',scale)
            weekly.append(w)
    return pd.DataFrame(rows),pd.concat(weekly,ignore_index=True),pieces


def collect_paired(pieces, reps, seed):
    rows = []
    for scale in ('raw','cal'):
        for a,b,name in CONTRASTS:
            diff = paired_bootstrap(pieces[scale][b],pieces[scale][a],reps,seed)
            diff = diff.rename(columns={'weekly_minus_four_week':'difference'})
            diff.insert(0,'comparison',name)
            diff.insert(0,'against',b)
            diff.insert(0,'arm',a)
            diff.insert(0,'calibration',scale)
            rows.append(diff)
    return pd.concat(rows,ignore_index=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tag',nargs='?',default='ks_latest')
    ap.add_argument('--engine',choices=('boss','corrected2x2'),default='boss')
    ap.add_argument('--model',default=None,
        help='Defaults to V2 (boss) or MG+PCS (corrected2x2).')
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--seed',type=int,default=20261011)
    ap.add_argument('--force-retune',action='store_true',
        help='Retune the reference hyperparameters on weeks <45.')
    ap.add_argument('--no-reuse-previous',action='store_true',
        help='Refit the four-week and weekly arms rather than load the previous sensitivity outputs.')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    tstart = time.time()
    m = load_engine(args.engine)
    args.model = args.model or ('V2' if args.engine=='boss' else 'MG+PCS')
    allowed = m.VAR if args.engine == 'boss' else m.MODELS
    if args.model not in allowed:
        raise ValueError(f'Unknown model {args.model!r}; select one of {list(allowed)}')
    if args.bootstrap < 1:
        raise ValueError('Bootstrap count must be positive.')

    pdir = ROOT / args.tag
    for fn in ('c.pkl','cw.npy','D.npy','ends.pkl'):
        if not (pdir/fn).exists():
            raise FileNotFoundError(f'Required panel input missing: {pdir/fn}')
    print('Project folder:',ROOT,flush=True)
    print('Loading panel...',flush=True)
    M = m.Panel(args.tag)
    if int(m.HOLD) != HOLD_START:
        raise ValueError(f'This analysis requires HOLD=45; source module has {m.HOLD}')
    htheta,source,reference = obtain_best(m,M,args.tag,args.engine,args.model,
                                         reuse=not args.force_retune)
    h,theta0 = htheta
    print(f'Model {args.engine}/{args.model}: locked hyperparameters {h} ({source})',flush=True)

    prev,prev_history,reuse_message = get_histories_and_preds(
        m,M,args.engine,args.model,h,theta0,pdir,
        no_reuse=args.no_reuse_previous or args.force_retune
    )
    print('Fitting ONCE at week 45 on county-weeks 0..44; no subsequent coefficient refits.',flush=True)
    frozen_raw,frozen_history = frozen_at45(
        m,M,args.engine,args.model,h,theta0,prev[4]['raw']
    )
    frozen_cal = calibration_four_week_schedule(m,M,frozen_raw)
    predictions = {
        'frozen_at45':dict(raw=frozen_raw,cal=frozen_cal),
        'refit_every4':prev[4],
        'refit_weekly':prev[1],
    }
    hist = pd.concat([prev_history,frozen_history],ignore_index=True)
    mask = M.lab & (M.tt >= HOLD_START)
    metrics,week_rows,components = collect_metrics(M,predictions,mask)
    comparisons = collect_paired(components,args.bootstrap,args.seed)
    reference_check = check_reference_score(reference,M,args.model,
                                            prev[4]['raw'],HOLD_START)
    print('\n=== RAW HOLDOUT (PRIMARY; NO RECALIBRATION) ===')
    print(metrics[metrics.calibration=='raw'].round(6).to_string(index=False),flush=True)
    print('\n=== RAW PAIRED DIFFERENCES (A minus B; matched week bootstrap) ===')
    print(comparisons[(comparisons.calibration=='raw') &
                      (comparisons.metric.isin(('capture10','capture25','within_week_c')))]
          .round(6).to_string(index=False),flush=True)
    print('\n=== CALIBRATED HOLDOUT (SECONDARY; RECALIBRATION UPDATES EVERY 4 WEEKS) ===')
    print(metrics[metrics.calibration=='cal'].round(6).to_string(index=False),flush=True)
    print('\n'+reference_check,flush=True)

    out = pdir / f'refit_three_way_{args.engine}_{args.model.replace("+","_")}'
    out.mkdir(parents=True,exist_ok=True)
    metrics.to_csv(out/'metrics.csv',index=False,float_format='%.10g')
    week_rows.to_csv(out/'week_level.csv',index=False,float_format='%.10g')
    comparisons.to_csv(out/'paired_differences.csv',index=False,float_format='%.10g')
    hist.to_csv(out/'parameter_updates.csv',index=False,float_format='%.10g')
    pd.to_pickle(dict(tag=args.tag,engine=args.engine,model=args.model,
                     hyperparameters=h,tt=M.tt,ii=M.ii,y=M.y,lab=M.lab,reg=M.reg,
                     predictions=predictions),out/'predictions.pkl')
    method = '\n'.join([
        'THREE-WAY COEFFICIENT REFITTING SENSITIVITY: FROZEN / EVERY 4 / WEEKLY',
        f'panel={args.tag} engine={args.engine} model={args.model}',
        f'locked structural hyperparameters={h}',
        f'parameter source={source}',
        f'panel weeks={M.W}, full case events={int(M.y[M.lab].sum())}',
        f'primary evaluated weeks >=45, events={int(M.y[mask].sum())}, weeks={len(np.unique(M.tt[mask]))}',
        'FROZEN: one fit at start of week 45 using all labels from weeks 0..44 only.',
        'FOUR: fits at weeks 8,12,...,44,48,... based solely on prior labels.',
        'WEEKLY: fits every week from week 8 based solely on earlier labels.',
        'Four-week arm uses week-44 fit at evaluation weeks 45-47, whereas',
        'frozen arm uses week-45 fit using one extra week of training data.',
        'All three: recent measles incidence and exposure measures update weekly.',
        'All three: same panel, risk sets, feature transformations, locked hyperparameters.',
        'PRIMARY metrics use RAW predictions: coefficients are truly frozen from week 45.',
        'SECONDARY cal: source four-week hazard scaling is updated from previously',
        'observed predictions/outcomes; only coefficients are frozen. Frozen arm uses',
        'four-week predictions prior to week 45 solely as calibration warm-up.',
        'Calibrated scores may reorder counties across focal vs non-focal groups.',
        'Metric counts/c-index are calculated within each forecast-week risk set.',
        'Pooled AUC reported descriptively, not week-risk-set concordance.',
        'The paired 95% bootstrap resamples full weeks (including zero-event weeks)',
        'and reports differences: every4 minus frozen, weekly minus frozen,',
        'and weekly minus every4. Bootstrap repeats='+str(args.bootstrap),
        'CIs do not establish equivalence or transportability to another outbreak.',
        'No retrospective spatial holdout: it was fitted using future calendar weeks.',
        'Reuse message: '+reuse_message,
        'Reference reproduction: '+reference_check,
        f'Runtime seconds={time.time()-tstart:.2f}',
    ])
    (out/'methodology.txt').write_text(method+'\n',encoding='utf-8')
    print(f'\nSaved six files in {out}',flush=True)
    return metrics, comparisons


if __name__ == '__main__':
    main()
