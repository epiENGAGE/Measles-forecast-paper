import sys
import time
import pandas as pd
import numpy as np
from model_plus import *

tag = sys.argv[1]
full = len(sys.argv) > 2 and sys.argv[2] == 'full'
t0 = time.time()
M = Panel(tag)
print(
    'panel', tag, M.n, M.W,
    'rows', len(M.tt),
    'events', int(M.y[M.lab].sum()),
    'focal events', int(M.y[M.lab & M.reg].sum()),
    flush=True
)

best = tune(M, log=lambda s: print(s, flush=True))
print('tuned', round(time.time()-t0), 's', flush=True)

res = {}
for sc in (('pooled', 'focal', 'oor') if full else ('pooled',)):
    r = rolling(M, best, sc)
    res[sc] = {
        'raw': r,
        'cal': {vn: calibrate(M, p) for vn, p in r.items()}
    }
    print('scope', sc, 'done', round(time.time()-t0), 's', flush=True)

# Existing spatial holdout logic, now for all old + new variants.
bo = tune(M, log=lambda s: print('oor-static', s, flush=True), mask=~M.reg)
st = {}
for vn, v in VAR.items():
    h, th0 = bo[vn]
    S, C, Gm, N = M.build(*h)
    rows = np.where(M.lab & ~M.reg)[0]
    th, f = fit(M, rows, S, C, Gm, v, x0=th0)
    te = np.where(M.reg)[0]
    p = np.full(len(M.tt), np.nan)
    p[te] = 1 - np.exp(-lam(
        th, S[te], C[te], Gm[te], M.P[te],
        M.xnc[te], M.xpl[te], M.Xsvi[te]
    ))
    st[vn] = (p, th, h)

res['oor_static'] = {
    'raw': {vn: z[0] for vn, z in st.items()},
    'params': {vn: (z[2], z[1]) for vn, z in st.items()}
}

# Full-data fits for parameters / optional forecast.
full_fit = {}
for vn, v in VAR.items():
    h, th0 = best[vn]
    S, C, Gm, N = M.build(*h)
    for sc, mask in (
        ('pooled', np.ones(len(M.tt), bool)),
        ('focal', M.reg)
    ):
        rows = np.where(M.lab & mask)[0]
        th, f = fit(M, rows, S, C, Gm, v, x0=th0)
        full_fit[(vn, sc)] = (h, th)

pd.to_pickle(
    dict(
        best=best, res=res, full_fit=full_fit,
        bench=benchmarks(M),
        tt=M.tt, ii=M.ii, y=M.y, lab=M.lab, reg=M.reg,
        P=M.P, d1=M.d1, rnd=M.rnd, W=M.W,
        svi_county=M.svi_county,
        svi_cols=SVI_COLS
    ),
    HERE + tag + '/results_plus.pkl'
)
print('saved results_plus.pkl', round(time.time()-t0), 's')
