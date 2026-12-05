#!/usr/bin/env python3
"""Paired whole-week bootstrap of pooled AUC differences, national weeks 45–91.
Place in code/; run with --run-dir pointing to an original unified 16-model output.
Uses calibrated saved forecasts, not weekly AUC averages; no fitting required.
"""
import argparse
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE = 'DG+PCS'
WEEKS = np.arange(45, 92)
KEY = ['week', 'fips']


def model_names():
    opts = sorted(itertools.product((False, True), repeat=4), key=lambda x: (sum(x), x))
    return [' + '.join([BASE] + [n for n, flag in zip(('ACS/SVI','MCS','MMR','HCS'), flags) if flag]) for flags in opts]


def pair_matrix(y, p, w, n):
    # K[i,j] counts concordant positive-week-i / negative-week-j pairs;
    # ties receive half credit, exactly as in pooled ROC AUC.
    positives = [p[(w == i) & (y == 1)] for i in range(n)]
    negatives = [np.sort(p[(w == i) & (y == 0)]) for i in range(n)]
    K = np.zeros((n,n))
    for i, pos in enumerate(positives):
        for j, neg in enumerate(negatives):
            K[i,j] = .5 * (np.searchsorted(neg,pos,'left').sum() + np.searchsorted(neg,pos,'right').sum())
    return K


def draws_auc(K, counts, denom):
    return ((counts @ K) * counts).sum(axis=1) / denom


def self_test():
    rng = np.random.default_rng(12)
    w = np.repeat(np.arange(5), 12)
    y = rng.integers(0,2,len(w)); p = rng.integers(0,6,len(w)) / 5
    K = pair_matrix(y,p,w,5)
    for _ in range(30):
        counts = np.bincount(rng.integers(0,5,5), minlength=5)
        weights = counts[w]
        if weights[y==1].sum() and weights[y==0].sum():
            d = weights[y==1].sum()*weights[y==0].sum()
            got = draws_auc(K,counts[None,:],np.array([d]))[0]
            np.testing.assert_allclose(got,roc_auc_score(y,p,sample_weight=weights),atol=1e-14)
    print('Self-test passed: exact pooled AUC agrees with sklearn, including ties and repeated weeks.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path,help='unified_16_models_* folder containing holdout_predictions and metrics')
    ap.add_argument('--reps',type=int,default=20000)
    ap.add_argument('--seed',type=int,default=20261117)
    ap.add_argument('--block-length',type=int,default=1,help='1 = original whole-week bootstrap; >1 = circular moving-block sensitivity')
    ap.add_argument('--self-test',action='store_true')
    args = ap.parse_args()
    self_test()
    if args.self_test: return
    if args.reps < 100 or not 1 <= args.block_length <= len(WEEKS): ap.error('Require reps >=100 and block-length 1–47')
    if args.run_dir is None:
        roots = {Path.cwd(),Path(__file__).resolve().parent.parent}
        candidates = sorted({p.resolve() for root in roots for p in root.glob('unified_16_models_*') if (p/'holdout_predictions'/'model_16.csv.gz').is_file()})
        if len(candidates)!=1: ap.error('Specify --run-dir explicitly. Need all original holdout_predictions/model_01.csv.gz through model_16.csv.gz. Found: '+str(candidates))
        folder=candidates[0]
    else: folder=args.run_dir.resolve()
    names=model_names()
    metrics=pd.read_csv(folder/'sixteen_model_holdout_metrics.csv')
    metrics=metrics[metrics.scale.eq('cal') & metrics.window.astype(str).eq('45-91')].set_index('model',verify_integrity=True)
    if set(metrics.index)!=set(names): raise ValueError('Metrics do not contain the exact 16 model specifications')
    missing=[str(folder/'holdout_predictions'/f'model_{i:02d}.csv.gz') for i in range(1,17) if not (folder/'holdout_predictions'/f'model_{i:02d}.csv.gz').is_file()]
    if missing: raise FileNotFoundError('Missing original prediction files: '+', '.join(missing))
    rows=[]; base_draws=None
    for i,name in enumerate(names,1):
        f=folder/'holdout_predictions'/f'model_{i:02d}.csv.gz'
        df=pd.read_csv(f,dtype={'fips':str},float_precision='round_trip')
        df['fips']=df.fips.str.zfill(5)
        df=df.sort_values(KEY).reset_index(drop=True)
        if df[KEY].isna().any().any() or df.duplicated(KEY).any(): raise ValueError(f'Invalid keys: {f}')
        if not np.array_equal(df.week.unique(),WEEKS) or len(df)!=89936 or df.first_report.sum()!=190 or not df.first_report.isin([0,1]).all(): raise ValueError(f'Wrong paper risk set: {f}')
        y=df.first_report.to_numpy(int); p=df.cal.to_numpy(float); w=df.week.to_numpy(int)-45
        if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError(f'Invalid probabilities: {f}')
        auc=roc_auc_score(y,p)
        # Verify against full-precision archived metrics, not rounded manuscript values.
        if abs(auc-metrics.loc[name,'auc'])>1e-7: raise ValueError(f'AUC mismatch {name}: {auc} vs {metrics.loc[name,"auc"]}; check run and model order')
        if i==1:
            keys=df[KEY+['first_report']].copy()
            if abs(auc-0.8323148839942434)>1e-7: raise ValueError('Baseline does not match archived paper run')
            rng=np.random.default_rng(args.seed); n=len(WEEKS); L=args.block_length
            starts=rng.integers(0,n,size=(args.reps,(n+L-1)//L))
            sample=((starts[:,:,None]+np.arange(L))%n).reshape(args.reps,-1)[:,:n]
            counts=np.zeros((args.reps,n),dtype=float)
            np.add.at(counts,(np.arange(args.reps)[:,None],sample),1)
            pos=np.bincount(w,weights=y,minlength=n); neg=np.bincount(w,weights=1-y,minlength=n)
            denom=(counts@pos)*(counts@neg); good=denom>0
            counts=counts[good]; denom=denom[good]
            if len(denom)<.99*args.reps: raise ValueError('Too many draws missing a class')
        elif not df[KEY+['first_report']].equals(keys): raise ValueError(f'Mismatched county-week keys/outcomes: {name}')
        K=pair_matrix(y,p,w,len(WEEKS))
        np.testing.assert_allclose(K.sum()/(y.sum()*(len(y)-y.sum())),auc,atol=1e-13)
        draws=draws_auc(K,counts,denom)
        if i==1: base_draws=draws; base_auc=auc; continue
        delta=draws-base_draws; lo,hi=np.quantile(delta,[.025,.975]); alo,ahi=np.quantile(draws,[.025,.975])
        # Optional simultaneous Bonferroni intervals for the 15 prelisted contrasts.
        blo,bhi=np.quantile(delta,[.025/15,1-.025/15])
        rows.append(dict(model=name,baseline=BASE,auc_baseline=base_auc,auc_extended=auc,delta_auc=auc-base_auc,delta_ci_low=lo,delta_ci_high=hi,extended_auc_ci_low=alo,extended_auc_ci_high=ahi,bonferroni_ci_low=blo,bonferroni_ci_high=bhi,positive_95ci=bool(lo>0),positive_bonferroni_ci=bool(blo>0),weeks=47,county_weeks=len(y),events=int(y.sum()),bootstrap_reps=len(denom),seed=args.seed,block_length=args.block_length))
        print(f'{name}: {auc-base_auc:+.5f} (95% CI {lo:+.5f}, {hi:+.5f})',flush=True)
    result=pd.DataFrame(rows).sort_values('delta_auc',ascending=False)
    dest=folder/f'sixteen_model_paired_auc_differences_block{args.block_length}_B{args.reps}_seed{args.seed}.csv'
    result.to_csv(dest,index=False)
    print('Saved:',dest)
    print('Intervals are conditional on existing fitted forecasts; ordinary week bootstrap does not account fully for temporal or repeated-county dependence. Comparisons exploratory; Bonferroni intervals optional.')

if __name__=='__main__': main()
