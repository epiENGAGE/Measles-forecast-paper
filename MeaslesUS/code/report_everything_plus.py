"""
Full boss-style results export + normalized mobility (V4) + four SVI themes (V5).

Run from the MeaslesUS project root in Spyder/IPython:
    %run code/report_everything_plus.py ks_latest

This replaces report_tables_plus.py. It writes the full set of boss-style result
outputs to tables_plus_full/ and does NOT overwrite the original boss tables.

Uses:
    ks_latest/results_plus.pkl
    ks_latest/capture_table_plus.csv
    paired_differences_plus.csv (if present)
    tables/paired_differences.csv (original boss package)
    tables/param_drift.csv (original boss package)
    vintage/vintage_holdo.csv (original boss snapshot aggregate results, if present)

It also refits V3b/V4/V5 at the selected parameter-history origin weeks used in
the write-up (8, 16, 28, 44, 60, 76, 92). This is the only potentially slow
part of this reporting script.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from model_plus import *

TAG = sys.argv[1] if len(sys.argv) > 1 else 'ks_latest'
ROOT = Path(HERE)
OUT = ROOT / 'tables_plus_full'
OUT.mkdir(exist_ok=True)

RESPLUS = ROOT / TAG / 'results_plus.pkl'
CAPPLUS = ROOT / TAG / 'capture_table_plus.csv'
if not RESPLUS.exists():
    raise FileNotFoundError(f'Missing {RESPLUS}. Run: %run code/run_plus.py {TAG} full')
if not CAPPLUS.exists():
    raise FileNotFoundError(f'Missing {CAPPLUS}. Run: %run code/eval_plus.py {TAG}')

R = pd.read_pickle(RESPLUS)
T = pd.read_csv(CAPPLUS)
C0 = pd.read_pickle(ROOT / TAG / 'c.pkl')

ALL_EVAL = 'all states' if (T['eval'] == 'all states').any() else 'all 33 states'


def one(scope, period, eval_group, model):
    z = T[(T.scope == scope) & (T.period == period) &
          (T['eval'] == eval_group) & (T.model == model)]
    return None if len(z) != 1 else z.iloc[0]


def pct_ci(r, stem, show_ci=True):
    if r is None or pd.isna(r.get(stem, np.nan)):
        return '—'
    v = float(r[stem])
    lo = r.get(stem + '_lo', np.nan)
    hi = r.get(stem + '_hi', np.nan)
    if (not show_ci) or pd.isna(lo) or pd.isna(hi):
        return f'{v:.0f}%'
    return f'{v:.0f}% ({float(lo):.0f}–{float(hi):.0f})'


def auc_fmt(r):
    return '—' if r is None or pd.isna(r.get('AUC', np.nan)) else f'{float(r.AUC):.2f}'


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan


# -----------------------------------------------------------------------------
# SECTION 10: SIDE ANALYSES REPORTED IN THE BOSS WRITE-UP
# -----------------------------------------------------------------------------
# These are the reported original side-analysis results. They are not V4/V5
# analyses and are retained here so the export contains the complete reported
# results framing rather than silently dropping this section.
SIDE = pd.DataFrame([
    {
        'Analysis': 'Hospital beds as care-seeking destination weight',
        'Reported result': 'AUC 0.827 pooled; 0.863 TX/NM/KS; 0.871 spatial holdout',
        'Original primary comparator': '0.844 pooled; 0.908 TX/NM/KS; 0.898 spatial holdout',
        'V4/V5 extension': 'Not the same model comparison; not rerun as a hospital-bed sensitivity analysis'
    },
    {
        'Analysis': 'HistGradientBoostingClassifier',
        'Reported result': 'AUC 0.82–0.84; top-10% capture 41–53% across feature sets',
        'Original primary comparator': 'No better than the primary model; earlier panel version',
        'V4/V5 extension': 'Not the same model class; not rerun as part of V4/V5'
    },
])
SIDE.to_csv(OUT / 'section10_side_analyses_original.csv', index=False)


# -----------------------------------------------------------------------------
# SECTION 11A: FINAL FITTED PARAMETERS - original rows + V3b/V4/V5
# -----------------------------------------------------------------------------
PARAM_NAMES = [
    'ln_mu', 'ln_kappa_G', 'ln_kappa_C', 'ln_kappa_M', 'alpha',
    'delta_N', 'delta_A', 'SVI_theme1', 'SVI_theme2', 'SVI_theme3', 'SVI_theme4'
]


def get_fit(vn, where):
    if where in ('pooled', 'focal'):
        h, th = R['full_fit'][(vn, where)]
    elif where == 'spatial':
        h, th = R['res']['oor_static']['params'][vn]
    else:
        raise ValueError(where)
    return tuple(h), np.asarray(th, dtype=float)


def parameter_row(label, vn, where):
    h, th = get_fit(vn, where)
    d = {'Fit': label, 'Variant': vn, 'Training': where}
    for k, v in zip(PARAM_NAMES, th):
        d[k] = v
    d['gamma'] = h[0] if len(h) > 0 else np.nan
    d['tau'] = h[1] if len(h) > 1 else np.nan
    d['care_a'] = h[2] if len(h) > 2 else np.nan
    d['care_rho_km'] = h[3] if len(h) > 3 else np.nan
    d['mob_beta'] = h[4] if len(h) > 4 else np.nan
    return d


param_specs = [
    ('V1 gravity, pooled', 'V1', 'pooled'),
    ('V2 care-seeking, pooled', 'V2', 'pooled'),
    ('V3 non-citizen option, pooled', 'V3', 'pooled'),
    ('V3, TX/NM/KS only', 'V3', 'focal'),
    ('V2, other states (spatial holdout)', 'V2', 'spatial'),
    ('V3b non-citizen + Anabaptist, pooled', 'V3b', 'pooled'),
    ('V4 normalized mobility, pooled', 'V4', 'pooled'),
    ('V5 mobility + four SVI themes, pooled', 'V5', 'pooled'),
    ('V4 normalized mobility, TX/NM/KS only', 'V4', 'focal'),
    ('V5 mobility + four SVI themes, TX/NM/KS only', 'V5', 'focal'),
    ('V4 normalized mobility, spatial holdout', 'V4', 'spatial'),
    ('V5 mobility + four SVI themes, spatial holdout', 'V5', 'spatial'),
]
PARAM_FINAL = pd.DataFrame([parameter_row(*x) for x in param_specs])
PARAM_FINAL.round(4).to_csv(OUT / 'section11a_fitted_parameters_plus.csv', index=False)


# -----------------------------------------------------------------------------
# SECTION 11B: HOW PARAMETERS CHANGED OVER TIME
# -----------------------------------------------------------------------------
# Use the boss package's exact V2/V3 drift output when available, then append
# V3b/V4/V5 fits at the same selected origin weeks shown in the write-up.
origins = [8, 16, 28, 44, 60, 76, 92]
old_drift_file = ROOT / 'tables' / 'param_drift.csv'
old_drift = pd.read_csv(old_drift_file) if old_drift_file.exists() else None

# Build the full panel once for the extension refits.
MP = Panel(TAG)


def component_shares(M, rows, S, C, Gm, th):
    lm, lkG, lkC, lkM, al, dn, dp, b1, b2, b3, b4 = th
    social = np.exp(dn*M.xnc[rows] + dp*M.xpl[rows] +
                    M.Xsvi[rows] @ np.array([b1, b2, b3, b4]))
    size = M.P[rows] ** al
    base = social * size * np.exp(lm)
    grav = social * size * np.exp(lkG) * S[rows]
    mob = social * size * np.exp(lkM) * Gm[rows]
    care = np.exp(lkC) * C[rows]
    tot = base.sum() + grav.sum() + mob.sum() + care.sum()
    if tot <= 0:
        return (np.nan, np.nan, np.nan, np.nan)
    return (base.sum()/tot, grav.sum()/tot, mob.sum()/tot, care.sum()/tot)


ext_hist = {}
for vn in ('V3b', 'V4', 'V5'):
    h, th0 = R['best'][vn]
    S, C, Gm, _ = MP.build(*h)
    th = None
    d = {}
    for t0 in origins:
        rw = np.where(MP.lab & (MP.tt < t0))[0]
        th, f = fit(MP, rw, S, C, Gm, VAR[vn], x0=th if th is not None else th0)
        shb, shg, shm, shc = component_shares(MP, rw, S, C, Gm, th)
        d[t0] = dict(
            events=int(MP.y[rw].sum()),
            ln_mu=th[0], ln_kappa_G=th[1], ln_kappa_C=th[2], ln_kappa_M=th[3],
            alpha=th[4], delta_N=th[5], delta_A=th[6],
            SVI_theme1=th[7], SVI_theme2=th[8], SVI_theme3=th[9], SVI_theme4=th[10],
            share_base=shb, share_gravity=shg, share_mobility=shm, share_care=shc,
            nll=f,
        )
    ext_hist[vn] = d

hist_rows = []
for t0 in origins:
    row = {'Origin week': t0}

    # Original boss V2/V3 columns.
    if old_drift is not None:
        v2 = old_drift[(old_drift.variant == 'V2') & (old_drift.origin == t0)]
        v3 = old_drift[(old_drift.variant == 'V3') & (old_drift.origin == t0)]
    else:
        v2 = v3 = pd.DataFrame()

    # Fall back to the event count from the extension fit if boss drift file absent.
    row['First cases so far'] = (
        int(v2.iloc[0].events) if len(v2) else ext_hist['V3b'][t0]['events']
    )
    row['V2 ln_mu'] = safe_float(v2.iloc[0].lnmu) if len(v2) else np.nan
    row['V2 ln_kappa_C'] = safe_float(v2.iloc[0].lnkC) if len(v2) else np.nan
    row['V2 alpha'] = safe_float(v2.iloc[0].alpha) if len(v2) else np.nan
    row['V2 care-seeking share'] = safe_float(v2.iloc[0].share_care) if len(v2) else np.nan
    row['V3 delta_N'] = safe_float(v3.iloc[0].dN) if len(v3) else np.nan

    # Bridge + extensions.
    b = ext_hist['V3b'][t0]
    m = ext_hist['V4'][t0]
    s = ext_hist['V5'][t0]
    row['V3b delta_N'] = b['delta_N']
    row['V3b delta_A'] = b['delta_A']
    row['V4 ln_kappa_M'] = m['ln_kappa_M']
    row['V4 mobility share'] = m['share_mobility']
    row['V4 care-seeking share'] = m['share_care']
    row['V4 delta_N'] = m['delta_N']
    row['V4 delta_A'] = m['delta_A']
    row['V5 SVI theme 1'] = s['SVI_theme1']
    row['V5 SVI theme 2'] = s['SVI_theme2']
    row['V5 SVI theme 3'] = s['SVI_theme3']
    row['V5 SVI theme 4'] = s['SVI_theme4']
    row['V5 mobility share'] = s['share_mobility']
    row['V5 care-seeking share'] = s['share_care']
    hist_rows.append(row)

PARAM_HIST = pd.DataFrame(hist_rows)
PARAM_HIST.round(4).to_csv(OUT / 'section11b_parameter_history_plus.csv', index=False)


# -----------------------------------------------------------------------------
# SECTION 13: ALL-STATES RESULTS + SNAPSHOT COLUMNS
# -----------------------------------------------------------------------------
rows_all = [
    ('Population rank', 'bench', 'B1 population rank'),
    ('Nearest recent case', 'bench', 'B2 nearest recent case (distance)'),
    ('Population within 150 km of a recent case', 'bench',
     'B3 population among counties within 150 km of a recent case'),
    ('Gravity', 'pooled', '+ recent-case gravity'),
    ('Gravity + care-seeking', 'pooled', '+ care-seeking flow'),
    ('+ non-citizen share', 'pooled', '+ non-citizen share'),
    ('+ non-citizen & Anabaptist (V3b)', 'pooled', '+ non-citizen & Anabaptist'),
    ('+ normalized mobility gravity (V4)', 'pooled', '+ mobility gravity'),
    ('+ four SVI themes (V5)', 'pooled', '+ four SVI themes'),
]

snap = {}
SNAPFILE = ROOT / 'vintage' / 'vintage_holdo.csv'
if SNAPFILE.exists():
    V = pd.read_csv(SNAPFILE)
    snap_map = {
        'Population rank': 'REAL-TIME snapshots: population rank',
        'Nearest recent case': 'REAL-TIME snapshots: nearest recent case',
        'Gravity': 'REAL-TIME snapshots: Gravity',
        'Gravity + care-seeking': 'REAL-TIME snapshots: Gravity + care-seeking',
        '+ non-citizen share': 'REAL-TIME snapshots: + non-citizen',
    }
    for out_name, src_name in snap_map.items():
        q = V[V.model == src_name]
        if len(q):
            snap[out_name] = q.iloc[0]

rows = []
for disp, scope, mod in rows_all:
    fwd = one(scope, 'holdout wk45+', ALL_EVAL, mod)
    val = one(scope, 'validation wk8-44', ALL_EVAL, mod)
    sv = snap.get(disp)
    rows.append({
        'Model': disp,
        'Forward AUC': auc_fmt(fwd),
        'Forward top 10%': pct_ci(fwd, 'top10', True),
        'Forward top 25%': pct_ci(fwd, 'top25', True),
        'Snapshot AUC': '—' if sv is None else f'{float(sv.AUC):.2f}',
        'Snapshot top 10%': '—' if sv is None else f'{int(sv.top10)}% ({str(sv.top10_ci).replace("-", "–")})',
        'Snapshot top 25%': '—' if sv is None else f'{int(sv.top25)}% ({str(sv.top25_ci).replace("-", "–")})',
        'Validation top 10%': pct_ci(val, 'top10', False),
        'Validation top 25%': pct_ci(val, 'top25', False),
    })
ALLTAB = pd.DataFrame(rows)
ALLTAB.to_csv(OUT / 'section13_all_states_plus.csv', index=False)


# -----------------------------------------------------------------------------
# SECTION 13 PAIRED COMPARISONS - boss original + extension comparisons
# -----------------------------------------------------------------------------
oldpair_file = ROOT / 'tables' / 'paired_differences.csv'
newpair_file = ROOT / 'paired_differences_plus.csv'
sec13_parts = []
if oldpair_file.exists():
    op = pd.read_csv(oldpair_file)
    op = op[op.comparison == 'pooled holdout wk45+, all states'].copy()
    op.insert(0, 'source', 'original boss comparison')
    sec13_parts.append(op)
if newpair_file.exists():
    npair = pd.read_csv(newpair_file)
    npair = npair[npair.comparison == 'pooled holdout wk45+, all states'].copy()
    npair.insert(0, 'source', 'V4/V5 extension')
    sec13_parts.append(npair)
SEC13PAIR = pd.concat(sec13_parts, ignore_index=True, sort=False) if sec13_parts else pd.DataFrame()
if len(SEC13PAIR):
    SEC13PAIR.round(4).to_csv(OUT / 'section13_paired_comparisons_plus.csv', index=False)


# -----------------------------------------------------------------------------
# SECTION 14: TX/NM/KS MAIN TABLE
# -----------------------------------------------------------------------------
rows_focal = [
    ('Population rank', 'bench', 'B1 population rank'),
    ('Nearest recent case', 'bench', 'B2 nearest recent case (distance)'),
    ('Population within 150 km of a recent case', 'bench',
     'B3 population among counties within 150 km of a recent case'),
    ('Gravity', 'model', '+ recent-case gravity'),
    ('Gravity + care-seeking', 'model', '+ care-seeking flow'),
    ('+ non-citizen share', 'model', '+ non-citizen share'),
    ('+ non-citizen & Anabaptist (V3b)', 'model', '+ non-citizen & Anabaptist'),
    ('+ normalized mobility gravity (V4)', 'model', '+ mobility gravity'),
    ('+ four SVI themes (V5)', 'model', '+ four SVI themes'),
]

rows = []
for disp, typ, mod in rows_focal:
    if typ == 'bench':
        spatial = one('bench', 'all weeks', 'TX/NM/KS', mod)
        pooled_val = one('bench', 'validation wk8-44', 'TX/NM/KS', mod)
        focal_val = pooled_val
    else:
        spatial = one('oor_static', 'all weeks', 'TX/NM/KS', mod)
        pooled_val = one('pooled', 'validation wk8-44', 'TX/NM/KS', mod)
        focal_val = one('focal', 'validation wk8-44', 'TX/NM/KS', mod)

    rows.append({
        'Model': disp,
        'Spatial AUC': auc_fmt(spatial),
        'Spatial top 10%': pct_ci(spatial, 'top10', True),
        'Spatial top 25%': pct_ci(spatial, 'top25', True),
        'Weeks 8-44, trained all states: AUC': auc_fmt(pooled_val),
        'Weeks 8-44, trained all states: top 10%': pct_ci(pooled_val, 'top10', False),
        'Weeks 8-44, trained all states: top 25%': pct_ci(pooled_val, 'top25', False),
        'Weeks 8-44, trained TX/NM/KS only: AUC': auc_fmt(focal_val),
        'Weeks 8-44, trained TX/NM/KS only: top 10%': pct_ci(focal_val, 'top10', False),
        'Weeks 8-44, trained TX/NM/KS only: top 25%': pct_ci(focal_val, 'top25', False),
    })
FOCALTAB = pd.DataFrame(rows)
FOCALTAB.to_csv(OUT / 'section14_TX_NM_KS_plus.csv', index=False)


# -----------------------------------------------------------------------------
# SECTION 14: BY-STATE TABLE
# -----------------------------------------------------------------------------
MM = Panel.__new__(Panel)
for k in ['tt', 'ii', 'y', 'lab', 'reg', 'P', 'd1', 'rnd']:
    setattr(MM, k, R[k])
MM.W = R.get('W', 92)
st = C0.state.values[MM.ii]

scores = {
    'Population rank': R['bench']['B1 population rank'],
    'Nearest recent case': R['bench']['B2 nearest recent case (distance)'],
    'Care-seeking model': R['res']['oor_static']['raw']['V2'],
    'Non-citizen + Anabaptist (V3b)': R['res']['oor_static']['raw']['V3b'],
    'Normalized mobility gravity (V4)': R['res']['oor_static']['raw']['V4'],
    'Four SVI themes (V5)': R['res']['oor_static']['raw']['V5'],
}

per = []
for state in ['TX', 'NM', 'KS', 'TX+NM+KS']:
    sm = MM.lab & (MM.reg if state == 'TX+NM+KS' else (st == state))
    for nm, sc in scores.items():
        m = sm & np.isfinite(sc)
        ws = weekstats(MM, sc, m)
        ev = ws[:, 2].sum()
        h10, h25 = boot_cap(ws)
        per.append({
            'State': state,
            'First cases': int(ev),
            'Model': nm,
            'AUC': round(roc_auc_score(MM.y[m], sc[m]), 2),
            'Top 10%': f'{100*ws[:,3].sum()/ev:.0f}% ({100*np.nanpercentile(h10,2.5):.0f}–{100*np.nanpercentile(h10,97.5):.0f})',
            'Top 25%': f'{100*ws[:,4].sum()/ev:.0f}% ({100*np.nanpercentile(h25,2.5):.0f}–{100*np.nanpercentile(h25,97.5):.0f})',
        })
PERTAB = pd.DataFrame(per)
PERTAB.to_csv(OUT / 'section14_by_state_plus.csv', index=False)


# -----------------------------------------------------------------------------
# SECTION 14 PAIRED COMPARISONS - boss original + extension comparisons
# -----------------------------------------------------------------------------
sec14_parts = []
if oldpair_file.exists():
    op = pd.read_csv(oldpair_file)
    op = op[op.comparison == 'spatial holdout, TX/NM/KS'].copy()
    op.insert(0, 'source', 'original boss comparison')
    sec14_parts.append(op)
if newpair_file.exists():
    npair = pd.read_csv(newpair_file)
    npair = npair[npair.comparison == 'spatial holdout, TX/NM/KS'].copy()
    npair.insert(0, 'source', 'V4/V5 extension')
    sec14_parts.append(npair)
SEC14PAIR = pd.concat(sec14_parts, ignore_index=True, sort=False) if sec14_parts else pd.DataFrame()
if len(SEC14PAIR):
    SEC14PAIR.round(4).to_csv(OUT / 'section14_paired_comparisons_plus.csv', index=False)


# -----------------------------------------------------------------------------
# SECTION 15, PANEL A: SAME HISTORICAL WEEK (WEEK 11), ORIGINAL + V3b/V4/V5
# -----------------------------------------------------------------------------
def week_top10_summary(model_name, score, week=11):
    k = np.where(MM.lab & (MM.tt == week) & np.isfinite(score))[0]
    # Reproduce the map script's within-week deterministic tie-breaking.
    tie = np.random.default_rng(1).random(len(k))
    order = np.lexsort((tie, -score[k]))
    nflag = int(np.ceil(0.10 * len(k)))
    top = k[order[:nflag]]
    events = k[MM.y[k] == 1]
    top_set = set(top.tolist())
    hits = [x for x in events if x in top_set]
    misses = [x for x in events if x not in top_set]

    def names(ix):
        vals = []
        for r in ix:
            ci = MM.ii[r]
            nm = str(C0.NAME.iloc[ci]).replace(' County', '')
            vals.append(f'{nm}, {C0.state.iloc[ci]}')
        return '; '.join(vals)

    return {
        'Week': week,
        'Model': model_name,
        'At-risk counties': len(k),
        'Top-10% flagged': nflag,
        'First-case counties': len(events),
        'Hits': len(hits),
        'Misses': len(misses),
        'Event capture': 100 * len(hits) / len(events) if len(events) else np.nan,
        'Hit counties': names(hits),
        'Missed counties': names(misses),
    }

SEC15A = pd.DataFrame([
    week_top10_summary('Gravity + care-seeking (V2)', R['res']['pooled']['cal']['V2']),
    week_top10_summary('Non-citizen + Anabaptist (V3b)', R['res']['pooled']['cal']['V3b']),
    week_top10_summary('Normalized mobility gravity (V4)', R['res']['pooled']['cal']['V4']),
    week_top10_summary('Four SVI themes (V5)', R['res']['pooled']['cal']['V5']),
])
SEC15A.round({'Event capture': 1}).to_csv(OUT / 'section15_week11_historical_replay_plus.csv', index=False)


# The boss's Panel B is a REAL-TIME VINTAGE snapshot week. The package includes
# only its aggregate vintage holdout table, not the saved week-90 V4/V5 vintage
# predictions. Preserve the reported original Panel B result in a separate row
# instead of substituting final-data V4/V5 predictions and pretending they are
# equivalent.
SEC15B = pd.DataFrame([{
    'Week': 90,
    'Analysis': 'Boss real-time snapshot Panel B',
    'At-risk counties': 1827,
    'Top-10% flagged': 183,
    'First-case counties': 19,
    'Hits': 12,
    'Misses': 7,
    'Event capture': 63.2,
    'V4/V5 status': 'Not run through the vintage snapshot pipeline; no equivalent V4/V5 snapshot result is available from results_plus.pkl'
}])
SEC15B.to_csv(OUT / 'section15_week90_snapshot_original.csv', index=False)


# -----------------------------------------------------------------------------
# OPTIONAL: copy current V4/V5 forecast into the report folder if already run.
# -----------------------------------------------------------------------------
forecast_plus = ROOT / 'next_week_forecast_plus.csv'
if forecast_plus.exists():
    pd.read_csv(forecast_plus).to_csv(OUT / 'week92_forecast_plus.csv', index=False)


# -----------------------------------------------------------------------------
# Console summary
# -----------------------------------------------------------------------------
pd.set_option('display.width', 300)
pd.set_option('display.max_columns', 40)

print('\n=== SECTION 11A: FINAL FITTED PARAMETERS ===')
print(PARAM_FINAL.round(3).to_string(index=False))
print('\n=== SECTION 11B: PARAMETER HISTORY ===')
print(PARAM_HIST.round(3).to_string(index=False))
print('\n=== SECTION 13: ALL-STATES RESULTS ===')
print(ALLTAB.to_string(index=False))
print('\n=== SECTION 14: TX/NM/KS RESULTS ===')
print(FOCALTAB.to_string(index=False))
print('\n=== SECTION 14: BY STATE ===')
print(PERTAB.to_string(index=False))
print('\n=== SECTION 15: WEEK 11 HISTORICAL REPLAY ===')
print(SEC15A[['Model','At-risk counties','Top-10% flagged','First-case counties','Hits','Misses','Event capture']].round(1).to_string(index=False))

print('\nSaved full boss-style result set to:', OUT)
for p in sorted(OUT.glob('*.csv')):
    print(' -', p.name)

print('\nSnapshot note: original boss snapshot results are preserved. V4/V5 snapshot cells remain')
print('unavailable because results_plus.pkl contains final-data rolling predictions, not the separate')
print('git-vintage snapshot predictions used for the boss snapshot analysis.')
