import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from model_plus import *

tag = 'ks_latest'
R = pd.read_pickle(HERE + tag + '/results_plus.pkl')
M = Panel.__new__(Panel)
for k in ['tt', 'ii', 'y', 'lab', 'reg']:
    setattr(M, k, R[k])
M.W = R.get('W', 92)


def platt(p):
    q = np.full_like(p, np.nan)
    lg = lambda x: np.log(np.clip(x, 1e-9, 1-1e-9) / (1-np.clip(x, 1e-9, 1-1e-9)))
    for t0 in range(TS, M.W, STEP):
        blk = np.isfinite(p) & (M.tt >= t0) & (M.tt < t0 + STEP)
        past = np.isfinite(p) & (M.tt < t0) & M.lab
        if t0-TS >= 12 and M.y[past].sum() >= 20:
            lr = LogisticRegression(C=1e6, max_iter=500).fit(
                lg(p[past]).reshape(-1, 1), M.y[past]
            )
            q[blk] = lr.predict_proba(lg(p[blk]).reshape(-1, 1))[:, 1]
        else:
            q[blk] = p[blk]
    return q


pc = {}
for vn in ('V3b', 'V4', 'V5'):
    pc[vn] = platt(R['res']['pooled']['raw'][vn])
pd.to_pickle(pc, HERE + tag + '/platt_preds_plus.pkl')

lg = lambda x: np.log(np.clip(x, 1e-9, 1-1e-9) / (1-np.clip(x, 1e-9, 1-1e-9)))
fin = {}
for vn in ('V3b', 'V4', 'V5'):
    p = R['res']['pooled']['raw'][vn]
    m = np.isfinite(p) & M.lab
    lr = LogisticRegression(C=1e6, max_iter=500).fit(
        lg(p[m]).reshape(-1, 1), M.y[m]
    )
    fin[vn] = (lr.intercept_[0], lr.coef_[0, 0])
    print(vn, 'final platt intercept/slope', np.round(fin[vn], 3))
pd.to_pickle(fin, HERE + tag + '/platt_final_plus.pkl')
