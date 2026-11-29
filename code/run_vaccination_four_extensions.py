#!/usr/bin/env python3
"""National weekly rolling comparison: DG+PCS and FOUR vaccination extensions.
"""
from pathlib import Path
from datetime import datetime
import sys
import json
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import run_figure2_seven_models as fig2
import measles_vaccination_fixed as vaccine

# Change ONLY if alternative historical school-year coverage is justified.
VACCINATION_PERIOD = '2018-2019'
RIDGE = 0.5
START_WEEK, END_WEEK, HOLDOUT = 8, 91, 45
SEED = 20261117

SPECS = [
    ('DG+PCS', False, ()),
    ('DG+PCS + vaccination', False, (6,)),
    ('DG+PCS + six ACS/SVI + vaccination', False, tuple(range(7))),
    ('DG+PCS + MCS + vaccination', True, (6,)),
    ('DG+PCS + six ACS/SVI + MCS + vaccination', True, tuple(range(7))),
]


def fit_extended(F, X, M, train, with_mobility, columns, start=None):
    nfeatures = len(columns)
    bounds = [(-16., 0.), (-16., 4.), (-16., 4.)]
    if with_mobility:
        bounds.append((-16., 4.))
    bounds.append((0., 2.))
    bounds += [(-1.5, 1.5)]*nfeatures
    defaults = [-9., -5., -5.]
    if with_mobility:
        defaults.append(-5.)
    defaults.append(0.6)
    defaults += [0.]*nfeatures
    initial = np.array(defaults if start is None else start, dtype=float)
    P, lnP, S, C, y = (F[k][train] for k in ('P','lnP','S','C','y'))
    mob = M[train]
    x = X[F['ii'][train]][:, columns] if nfeatures else np.empty((len(train), 0))

    def objective(theta):
        lm, ld, lc = theta[:3]
        j = 3
        if with_mobility:
            lmob = theta[j]
            j += 1
        alpha = theta[j]
        beta = theta[j+1:]
        tmu = P**alpha * np.exp(lm)
        tdg = P**alpha * np.exp(ld) * S
        tpcs = np.exp(lc)*C
        tmob = np.exp(lmob)*mob if with_mobility else np.zeros_like(P)
        h = tmu + tdg + tpcs + tmob
        mul = np.exp(np.clip(x@beta, -20., 20.)) if nfeatures else np.ones_like(P)
        lam = np.maximum(h*mul, 1e-12)
        positive = y > 0
        value = float(lam[~positive].sum() - np.log(-np.expm1(-lam[positive])).sum()
                      + 0.05*(alpha-1.)**2 + RIDGE*np.sum(beta**2))
        derivative = np.ones(len(lam))
        derivative[positive] = -1./np.expm1(np.minimum(lam[positive], 100.))
        parts = [tmu*mul, tdg*mul, tpcs*mul]
        if with_mobility:
            parts.append(tmob*mul)
        parts.append((tmu+tdg)*lnP*mul)
        if nfeatures:
            parts.extend((lam[:,None]*x).T)
        grad = np.asarray(parts) @ derivative
        grad[j] += 0.1*(alpha-1.)
        if nfeatures:
            grad[j+1:] += 2*RIDGE*beta
        return value, grad

    opt = minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=bounds,
                   options={'maxiter':200,'ftol':1e-9})
    if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
        raise RuntimeError('Nonfinite fit: vaccination extension')
    if not opt.success:
        warnings.warn(f'Optimizer warning: {opt.message}')
    return opt.x


def predict_extended(F, X, M, test, theta, with_mobility, columns):
    lm, ld, lc = theta[:3]
    j = 3
    if with_mobility:
        lmob = theta[j]
        j += 1
    alpha = theta[j]
    beta = theta[j+1:]
    h = (F['P'][test]**alpha * (np.exp(lm)+np.exp(ld)*F['S'][test])
         + np.exp(lc)*F['C'][test])
    if with_mobility:
        h = h + np.exp(lmob)*M[test]
    if columns:
        cov = X[F['ii'][test]][:, columns]
        h = h * np.exp(np.clip(cov@beta,-20.,20.))
    return -np.expm1(-np.maximum(h, 1e-12))


def main():
    root = fig2.find_project()
    sys.path.insert(0,str(root/'code'))
    import acs_dgpcs_forward_holdout as core
    assert tuple(float(v) for v in (core.GAMMA,core.TAU,core.POP_EXPONENT,core.RHO_KM)) == fig2.PAPER_SETTINGS
    if float(core.RIDGE) != RIDGE:
        raise RuntimeError('Ridge does not match original ACS/SVI script')
    if VACCINATION_PERIOD == '2024-2025':
        raise ValueError('2024-2025 school-year coverage is not approved for prospective 2025 forecasts')

    c,cw,D,ends = core.load_panel(root,'ks_latest')
    F = core.construct_rows(c,cw,D)
    F['S'] = F['S'].astype(np.float32).astype(float)
    F['C'] = F['C'].astype(np.float32).astype(float)
    panel = (len(c),cw.shape[1],int(F['y'].sum()),int(F['y'][F['tt']>=HOLDOUT].sum()))
    if panel != (2153,92,360,190):
        raise RuntimeError(f'Unexpected paper panel {panel}; expected 2153,92,360,190')

    six,acs_path = fig2.load_six(root,c)
    path = root/'vaxrates_counties.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing vaccination CSV: {path}')
    raw_vax,source_audit = vaccine.load_vaccination(path,VACCINATION_PERIOD)
    z_vax,vax_audit,coverage_audit = vaccine.standardize_vaccination(raw_vax,c)
    X = np.column_stack([six,z_vax])  # index 6 is vaccination
    mob_matrix,mob_path = fig2.load_mcs(root,c,cw)
    M = mob_matrix[F['ii'],F['tt']].astype(float)
    tie = np.random.default_rng(1).random(len(F['tt']))

    out = root/f'vaccination_four_extensions_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    out.mkdir(parents=True,exist_ok=False)
    print('OUTPUT:',out,flush=True)
    print('Vaccination coverage school year:',VACCINATION_PERIOD,flush=True)
    print('Vaccination coverage:',coverage_audit['matched_valid_rate_counties'],
          '/',len(c),'matched counties; missing median-imputed:',
          coverage_audit['missing_rate_counties'],flush=True)
    vax_audit.to_csv(out/'vaccination_covariate_audit.csv',index=False)
    (out/'input_audit.json').write_text(json.dumps({
        'school_year':VACCINATION_PERIOD,
        'vaccination_source':str(path),'acs_svi_source':str(acs_path),
        'mobility_source':str(mob_path),'source_quality':source_audit,
        'county_coverage':coverage_audit,
        'note':'Confirm the source rate measures MMR coverage and the covered population.'
    },indent=2),encoding='utf-8')

    rows=[]; weekly=[]; predictions={}
    for name,with_mobility,cols in SPECS:
        print('\nFITTING:',name,flush=True)
        pred=np.full(len(F['tt']),np.nan)
        previous=None
        history=[]
        for t in range(START_WEEK,END_WEEK+1):
            train=np.flatnonzero(F['tt']<t)
            test=np.flatnonzero(F['tt']==t)
            if not len(train) or not np.any(F['y'][train]):
                raise RuntimeError(f'No training reports before week {t}')
            if name=='DG+PCS':
                previous=core.fit_one(train,F,six,[],start=previous)
                pred[test]=core.predict(previous,F,six,[],test)
            else:
                previous=fit_extended(F,X,M,train,with_mobility,cols,start=previous)
                pred[test]=predict_extended(F,X,M,test,previous,with_mobility,cols)
            history.append(dict(week=t,training_events=int(F['y'][train].sum()),
                                **{f'parameter_{i}':float(v) for i,v in enumerate(previous)}))
            if t==START_WEEK or (t+1)%10==0 or t==END_WEEK:
                print(f'  week {t}: train events {int(F["y"][train].sum())}',flush=True)
        pd.DataFrame(history).to_csv(out/f'coefficients_{SPECS.index((name,with_mobility,cols))+1}.csv',index=False)
        predictions[name]=pred
        calibrated=core.historical_recalibrate(F,pred)
        for variant,p in [('raw',pred),('calibrated',calibrated)]:
            for lo,hi in [(45,91),(8,91)]:
                metrics,ww=fig2.score(F,p,lo,hi,tie)
                rows.append(dict(model=name,variant=variant,window=f'{lo}-{hi}',**metrics))
                for week,n,events,h10,h25 in ww:
                    weekly.append(dict(model=name,variant=variant,window=f'{lo}-{hi}',
                                       week=week,eligible=n,events=events,hits10=h10,hits25=h25))
        if name=='DG+PCS':
            audit,_=fig2.score(F,calibrated,45,91,tie)
            print('BASELINE AUDIT:',audit['hit10'],'/',audit['events'],'top10;',
                  audit['hit25'],'top25; AUC',round(audit['auc'],6),flush=True)
            if ((audit['events'],audit['hit10'],audit['hit25'])!=(190,99,148)
                or abs(audit['auc']-.832315)>.002):
                raise RuntimeError('Baseline does not reproduce manuscript; stopping before extensions.')

    results=pd.DataFrame(rows)
    results.to_csv(out/'vaccination_model_comparison.csv',index=False)
    pd.DataFrame(weekly).to_csv(out/'vaccination_weekly_hits.csv',index=False)
    df=pd.DataFrame({'fips':c.fips.iloc[F['ii']].to_numpy(),
                     'week':F['tt'],'event':F['y']})
    for k,(name,_,_) in enumerate(SPECS):
        df[f'model_{k+1}_raw']=predictions[name]
        df[f'model_{k+1}_calibrated']=core.historical_recalibrate(F,predictions[name])
    df.to_csv(out/'vaccination_county_week_predictions.csv',index=False)
    chosen=results[(results.window=='45-91')&(results.variant=='calibrated')].copy()
    chosen['delta_hits10']=chosen.hit10-int(chosen.iloc[0].hit10)
    chosen['delta_hits25']=chosen.hit25-int(chosen.iloc[0].hit25)
    chosen.to_csv(out/'vaccination_holdout_summary.csv',index=False)
    print('\nNATIONAL FORWARD HOLDOUT (weeks 45-91):',flush=True)
    print(chosen[['model','events','hit10','capture10','hit25','capture25','auc','delta_hits10','delta_hits25']]
          .to_string(index=False,float_format=lambda x:f'{x:.3f}'),flush=True)
    print('\nSAVED:',out,flush=True)

if __name__=='__main__':
    main()
