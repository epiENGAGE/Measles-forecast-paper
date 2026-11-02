import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from model_plus import *

R = pd.read_pickle(HERE + 'ks_latest/results_plus.pkl')
M = Panel.__new__(Panel)
for k in ['tt', 'ii', 'y', 'lab', 'reg', 'P', 'd1', 'rnd']:
    setattr(M, k, R[k])
M.W = R.get('W', 92)

hold = M.lab & (M.tt >= HOLD)
val = M.lab & (M.tt >= TS) & (M.tt < HOLD)
rng = np.random.default_rng(3)
rows = []

settings = [
    ('pooled holdout wk45+, all states', hold, R['res']['pooled']['cal']),
    ('pooled validation wk8-44, all states', val, R['res']['pooled']['cal']),
    ('spatial holdout, TX/NM/KS', M.lab & M.reg,
     {v: R['res']['oor_static']['raw'][v] for v in VAR})
]

# These directly test the two additions requested:
# V4 vs V3b = incremental mobility gravity
# V5 vs V4  = incremental four SVI themes
pairs = [
    ('V4 + mobility gravity', 'V3b existing model', 'V4', 'V3b'),
    ('V5 + four SVI themes', 'V4 + mobility gravity', 'V5', 'V4'),
]

for setting, mask, mods in settings:
    for aname, bname, av, bv in pairs:
        wa = weekstats(M, mods[av], mask)
        wb = weekstats(M, mods[bv], mask)
        n = len(wa)
        idx = np.random.default_rng(7).integers(0, n, (2000, n))

        def capb(ws, j):
            ev = ws[idx, 2].sum(1)
            return ws[idx, j].sum(1) / ev

        for j, metric in ((3, 'top10'), (4, 'top25')):
            d = capb(wa, j) - capb(wb, j)
            rows.append(dict(
                comparison=setting, a=aname, b=bname, metric=metric,
                diff_pts=100*(wa[:, j].sum()/wa[:, 2].sum() - wb[:, j].sum()/wb[:, 2].sum()),
                lo=100*np.percentile(d, 2.5),
                hi=100*np.percentile(d, 97.5),
                P_a_better=(d > 0).mean()
            ))

        sa, sb = mods[av], mods[bv]
        ok = np.isfinite(sa) & np.isfinite(sb)
        wk = np.unique(M.tt[mask])
        rows_by = {w: np.where(mask & (M.tt == w))[0] for w in wk}
        d = []
        for _ in range(300):
            ix = np.concatenate([rows_by[w] for w in rng.choice(wk, len(wk))])
            ix = ix[ok[ix]]
            if M.y[ix].sum() > 0:
                d.append(
                    roc_auc_score(M.y[ix], sa[ix]) -
                    roc_auc_score(M.y[ix], sb[ix])
                )
        ia = np.where(mask & ok)[0]
        pt = roc_auc_score(M.y[ia], sa[ia]) - roc_auc_score(M.y[ia], sb[ia])
        rows.append(dict(
            comparison=setting, a=aname, b=bname, metric='AUC',
            diff_pts=pt,
            lo=np.percentile(d, 2.5),
            hi=np.percentile(d, 97.5),
            P_a_better=(np.array(d) > 0).mean()
        ))

T = pd.DataFrame(rows)
T.round(3).to_csv(HERE + 'paired_differences_plus.csv', index=False)
pd.set_option('display.width', 200)
print(T.round(3).to_string(index=False))
print('\nSaved:', HERE + 'paired_differences_plus.csv')
