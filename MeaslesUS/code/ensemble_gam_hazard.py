"""
Quick ensemble check: existing MG+PCS hazard model + GAM.

Run from MeaslesUS root:
    %run code/ensemble_gam_hazard.py ks_latest

Uses estimator_compare_mg_pcs_predictions.pkl produced by the completed
estimator comparison. No model is refit.

Two ensembles:
  1) 50/50 probability average (pre-specified, no tuning)
  2) Weight chosen ONLY on nationwide validation weeks 8-44 by AUC,
     then locked for forward holdout and spatial holdout.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from mobility_2x2_pharmacy import Panel, TS, HOLD, metric_row
from estimator_compare_mg_pcs import paired_vs_reference


def blend(hazard, gam, w_hazard):
    """w_hazard * hazard + (1-w_hazard) * GAM."""
    out = np.full_like(np.asarray(hazard, dtype=float), np.nan)
    h = np.asarray(hazard, dtype=float)
    g = np.asarray(gam, dtype=float)
    ok = np.isfinite(h) & np.isfinite(g)
    out[ok] = w_hazard*h[ok] + (1.0-w_hazard)*g[ok]
    return out


def auc_on(y, score, mask):
    ok = mask & np.isfinite(score)
    return roc_auc_score(y[ok], score[ok])


def main(tag):
    outdir = ROOT / tag
    infile = outdir / 'estimator_compare_mg_pcs_predictions.pkl'
    if not infile.exists():
        raise FileNotFoundError(
            f'Missing {infile}. Run estimator_compare_mg_pcs.py first.'
        )

    d = pd.read_pickle(infile)
    M = Panel(tag)

    # Rolling pooled predictions are already calibrated exactly as in the estimator comparison.
    hazard_roll = np.asarray(d['hazard_reference']['rolling']['pooled'], dtype=float)
    gam_roll = np.asarray(d['rolling']['pooled']['cal']['GAM'], dtype=float)

    # Spatial predictions are raw for both methods, matching the boss spatial design.
    hazard_spatial = np.asarray(d['hazard_reference']['spatial'], dtype=float)
    gam_spatial = np.asarray(d['spatial']['GAM'], dtype=float)

    val = M.lab & (M.tt >= TS) & (M.tt < HOLD)
    hold = M.lab & (M.tt >= HOLD)
    focal_all = M.lab & M.reg

    # 1) Pre-specified 50/50 blend.
    ens50_roll = blend(hazard_roll, gam_roll, 0.50)
    ens50_spatial = blend(hazard_spatial, gam_spatial, 0.50)

    # 2) Exploratory weight selection, using validation only.
    grid = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    tune_rows = []
    for w in grid:
        s = blend(hazard_roll, gam_roll, w)
        tune_rows.append({
            'hazard_weight': w,
            'GAM_weight': 1-w,
            'validation_AUC': auc_on(M.y, s, val),
        })
    tune = pd.DataFrame(tune_rows)
    best = tune.loc[tune['validation_AUC'].idxmax()]
    w_best = float(best['hazard_weight'])

    ens_tuned_roll = blend(hazard_roll, gam_roll, w_best)
    ens_tuned_spatial = blend(hazard_spatial, gam_spatial, w_best)

    rows = []
    settings = [
        ('Nationwide forward holdout wk45+', hold,
         {'hazard_MG+PCS': hazard_roll,
          'GAM': gam_roll,
          'ensemble_50_50': ens50_roll,
          'ensemble_validation_AUC_weight': ens_tuned_roll}),
        ('Nationwide validation wk8-44', val,
         {'hazard_MG+PCS': hazard_roll,
          'GAM': gam_roll,
          'ensemble_50_50': ens50_roll,
          'ensemble_validation_AUC_weight': ens_tuned_roll}),
        ('Spatial holdout TX/NM/KS: trained on other states', focal_all,
         {'hazard_MG+PCS': hazard_spatial,
          'GAM': gam_spatial,
          'ensemble_50_50': ens50_spatial,
          'ensemble_validation_AUC_weight': ens_tuned_spatial}),
    ]

    for setting, mask, scores in settings:
        for name, score in scores.items():
            rows.append(metric_row(M, score, mask, setting, name))

    T = pd.DataFrame(rows)
    T.to_csv(outdir / 'ensemble_gam_hazard_table.csv', index=False)
    tune.to_csv(outdir / 'ensemble_gam_hazard_weight_scan_validation.csv', index=False)

    # Paired differences versus hazard for the two ensemble variants.
    paired = []
    for setting, mask, scores in settings:
        subset = {
            'hazard_MG+PCS': scores['hazard_MG+PCS'],
            'ensemble_50_50': scores['ensemble_50_50'],
            'ensemble_validation_AUC_weight': scores['ensemble_validation_AUC_weight'],
        }
        paired += paired_vs_reference(
            M, subset, subset['hazard_MG+PCS'], mask, setting
        )
    P = pd.DataFrame(paired)
    P.to_csv(outdir / 'ensemble_gam_hazard_paired_vs_hazard.csv', index=False)

    print('\nVALIDATION-ONLY WEIGHT SELECTION')
    print(f'  selected hazard weight = {w_best:.2f}')
    print(f'  selected GAM weight    = {1-w_best:.2f}')
    print(f"  validation AUC          = {best['validation_AUC']:.3f}")

    print('\n=== HAZARD + GAM ENSEMBLE CHECK ===')
    cols = ['setting','model','events','AUC','top10','top10_lo','top10_hi','top25','top25_lo','top25_hi']
    print(T[cols].to_string(index=False, float_format=lambda x: f'{x:.3f}'))

    print('\n=== PAIRED DIFFERENCES VS HAZARD ===')
    show = P[P['method'].isin(['ensemble_50_50','ensemble_validation_AUC_weight'])]
    print(show.to_string(index=False, float_format=lambda x: f'{x:.3f}'))

    print('\nSaved:')
    print(' - ensemble_gam_hazard_table.csv')
    print(' - ensemble_gam_hazard_weight_scan_validation.csv')
    print(' - ensemble_gam_hazard_paired_vs_hazard.csv')


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'ks_latest'
    main(tag)
