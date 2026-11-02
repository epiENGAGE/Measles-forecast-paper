import pandas as pd
import numpy as np
from model_plus import *

tag = 'ks_latest'
M = Panel(tag)
R = pd.read_pickle(HERE + tag + '/results_plus.pkl')
finall = pd.read_pickle(HERE + tag + '/platt_final_plus.pkl')
W = M.W
c = M.c
out = None

for vn in ('V3b', 'V4', 'V5'):
    h, th = R['full_fit'][(vn, 'pooled')]
    S, C, Gm, N = M.build(*h)
    te = np.where(M.tt == W)[0]
    p = 1 - np.exp(-lam(
        th, S[te], C[te], Gm[te], M.P[te],
        M.xnc[te], M.xpl[te], M.Xsvi[te]
    ))
    fin = finall[vn]
    lg = np.log(np.clip(p, 1e-9, 1-1e-9) / (1-np.clip(p, 1e-9, 1-1e-9)))
    p = 1 / (1 + np.exp(-(fin[0] + fin[1]*lg)))

    d = pd.DataFrame({
        'fips': c.fips.values[M.ii[te]],
        'county': c.NAME.values[M.ii[te]],
        'state': c.state.values[M.ii[te]],
        'population': np.round(M.pop[M.ii[te]]*1e5),
        'prob_' + vn: p
    })
    if vn == 'V5':
        z = M.svi_county[M.ii[te], :]
        for j, col in enumerate(SVI_COLS):
            d[col + '_z'] = z[:, j]
    out = d if out is None else out.merge(d, on=['fips', 'county', 'state', 'population'], how='left')

out = out.sort_values('prob_V5', ascending=False)
out['rank_V5'] = np.arange(1, len(out)+1)
out.round(6).to_csv(HERE + 'next_week_forecast_plus.csv', index=False)
print('at risk', len(out), 'expected new counties under V5', round(out.prob_V5.sum(), 1))
print(out.head(20)[['rank_V5', 'county', 'state', 'population', 'prob_V3b', 'prob_V4', 'prob_V5']].to_string(index=False))
print('\nSaved:', HERE + 'next_week_forecast_plus.csv')
