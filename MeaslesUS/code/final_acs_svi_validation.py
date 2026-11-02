#!/usr/bin/env python3
r"""FINAL, consolidated DG--PCS + ACS/SVI robustness evaluation.

Run in Spyder (after placing in MeaslesUS/code):
    runfile(r'C:\Users\nj7786\Downloads\MeaslesUS\code\final_acs_svi_validation.py',
            args='--project-root .',
            wdir=r'C:\Users\nj7786\Downloads\MeaslesUS')

Uses the pre-existing ACS cache, county panel, and original results.pkl.
Does NOT contact Census, use an API key, overwrite existing forecasts, or
select a winning model based on held-out TX/NM/KS outcomes.

Produces: final_acs_svi_validation/FINAL_REPORT.txt and audit CSVs.

Scope/limits: geographic transfer, prospective-style rolling predictions,
development-only penalty selection, diagnostic baseline reproduction. Since
these historical counties and weeks were previously examined, this remains
post-hoc robustness analysis, NOT genuinely new/outside-sample confirmation.
"""
from __future__ import annotations
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

BASE_NAME = 'DG--PCS baseline'
EXT_NAME = 'DG--PCS + all 9 ACS + 4 SVI'
FEATURES = ['noncitizen_share','poverty_lt150','no_high_school','age_under18',
            'no_medicaid','uninsured','below_poverty','bachelors',
            'snap_households','svi_theme_1','svi_theme_2','svi_theme_3','svi_theme_4']
FOCAL = ('TX','NM','KS')
B = 5000
SEED = 20261031


def emit(text, report):
    s = str(text)
    print(s, flush=True)
    report.append(s)


def outcome_metrics(F, probs, take):
    mask = take & np.isfinite(probs)
    if int(F['y'][mask].sum()) == 0:
        return {'eligible_county_weeks': int(mask.sum()), 'events': 0, 'AUC': np.nan,
                'logloss': np.nan, 'Brier': np.nan, 'predicted_to_observed': np.nan}
    y = F['y'][mask]
    p = np.clip(probs[mask],1e-12,1-1e-9)
    return {'eligible_county_weeks':int(mask.sum()), 'events':int(y.sum()),
            'AUC':float(roc_auc_score(y,p)) if len(np.unique(y)) > 1 else np.nan,
            'logloss':float(log_loss(y,p,labels=[0,1])),
            'Brier':float(brier_score_loss(y,p)),
            'predicted_to_observed':float(p.sum()/y.sum())}


def weekly(F, p, take, tie):
    mask = take & np.isfinite(p)
    records=[]
    for week in np.unique(F['tt'][mask]):
        idx=np.flatnonzero(mask & (F['tt'] == week))
        rank=np.lexsort((tie[idx],-p[idx]))
        k10=max(1,int(np.ceil(0.1*len(idx))))
        k25=max(1,int(np.ceil(0.25*len(idx))))
        y=F['y'][idx][rank]
        records.append({'week':int(week),'at_risk':len(idx),'events':int(y.sum()),
                        'top10_hits':int(y[:k10].sum()),
                        'top25_hits':int(y[:k25].sum())})
    return pd.DataFrame(records, columns=['week','at_risk','events','top10_hits','top25_hits'])


def summarize_weekly(ws):
    e=int(ws.events.sum()) if len(ws) else 0
    if not e:
        return {'events':0,'top10_hits':0,'top25_hits':0,'top10_pct':np.nan,'top25_pct':np.nan}
    h10=int(ws.top10_hits.sum());h25=int(ws.top25_hits.sum())
    return {'events':e,'top10_hits':h10,'top25_hits':h25,
            'top10_pct':100*h10/e,'top25_pct':100*h25/e}


def bootstrap_diffs(a,b,nrep=B,seed=SEED):
    if list(a.week) != list(b.week) or not np.array_equal(a.events,b.events):
        raise ValueError('Cannot compare models: different evaluation weeks/outcomes')
    e=a.events.to_numpy(int); n=len(e)
    if e.sum() == 0:
        return {'ci10':[None,None],'ci25':[None,None], 'simultaneous10':[None,None],
                'simultaneous25':[None,None]}
    a10=a.top10_hits.to_numpy(int); b10=b.top10_hits.to_numpy(int)
    a25=a.top25_hits.to_numpy(int); b25=b.top25_hits.to_numpy(int)
    obs=np.array([100*(b10-a10).sum()/e.sum(),100*(b25-a25).sum()/e.sum()])
    rng=np.random.default_rng(seed)
    chunks=[]
    for k in range(0,nrep,1000):
        ids=rng.integers(0,n,size=(min(1000,nrep-k),n))
        den=e[ids].sum(axis=1)
        ok=den>0
        delta=np.column_stack([100*(b10-a10)[ids].sum(1)[ok]/den[ok],
                               100*(b25-a25)[ids].sum(1)[ok]/den[ok]])
        chunks.append(delta)
    vals=np.concatenate(chunks,axis=0)
    lo,hi=np.percentile(vals,[2.5,97.5],axis=0)
    margin=np.percentile(np.max(np.abs(vals-obs),axis=1),95)
    return {'delta10_pp':float(obs[0]),'delta25_pp':float(obs[1]),
            'ci10':[float(lo[0]),float(hi[0])], 'ci25':[float(lo[1]),float(hi[1])],
            'simultaneous10':[float(obs[0]-margin),float(obs[0]+margin)],
            'simultaneous25':[float(obs[1]-margin),float(obs[1]+margin)]}


def safe_floats(d):
    return {k:(None if isinstance(v,float) and not np.isfinite(v) else v)
            for k,v in d.items()}


def load_inputs(root,tag,core):
    c,cw,D,ends=core.load_panel(root,tag)
    xfile=root/'acs_dgpcs_audit'/'ACS_model_covariates_standardized.csv'
    if not xfile.exists():
        raise FileNotFoundError(f'Missing {xfile}: first run the ACS script once.')
    t=pd.read_csv(xfile,dtype={'fips':str})
    missing=set(FEATURES)-set(t.columns.str.replace('_standardized',''))
    if missing:
        raise RuntimeError('Missing previously audited ACS/SVI features: '+', '.join(sorted(missing)))
    cols=[s+'_standardized' for s in FEATURES]
    if t.fips.duplicated().any():
        raise RuntimeError('Duplicate FIPS in standardized covariates')
    merged=c[['fips']].merge(t[['fips']+cols],on='fips',how='left',validate='one_to_one')
    X=merged[cols].to_numpy(float)
    if not np.isfinite(X).all():
        raise RuntimeError('Missing/nonfinite ACS/SVI features; do not silently impute new values.')
    F=core.construct_rows(c,cw,D)
    # Match the original implementation's float32 exposure arrays in model.py.
    F['S']=F['S'].astype(np.float32).astype(float)
    F['C']=F['C'].astype(np.float32).astype(float)
    # Avoid even unsupervised use of focal-county distribution for z-score scale
    # in geographic transfer (original imputations/winsorization are still based
    # on fixed, pre-outbreak geographic covariates, never outcomes).
    other=~c.state.isin(FOCAL).to_numpy()
    mu=X[other].mean(0)
    sd=X[other].std(0)
    sd=np.where(sd<1e-8,1,sd)
    X=(X-mu)/sd
    return F,X,ends,c


def load_saved_baseline(root,tag,F):
    pth=root/tag/'results.pkl'
    if not pth.exists():
        raise FileNotFoundError('Missing original '+str(pth))
    r=pd.read_pickle(pth)  # User's own local results.pkl only.
    tt=np.asarray(r['tt'],int); ii=np.asarray(r['ii'],int)
    y=np.asarray(r['y'],float); lab=np.asarray(r['lab'],bool)
    n=len(F['tt'])
    if not (np.array_equal(tt[:n],F['tt']) and np.array_equal(ii[:n],F['ii'])
            and np.array_equal(y[:n],F['y']) and lab[:n].all()):
        raise RuntimeError('Saved original predictions do not align with current county risk rows.')
    if len(tt)<n:
        raise RuntimeError('Insufficient rows in saved baseline')
    original=np.asarray(r['res']['pooled']['cal']['V2'],float)[:n]
    tie=np.asarray(r['rnd'],float)[:n]
    h,params=r['best']['V2']
    return original,tie,h,np.asarray(params,float)


def legacy_baseline_reproduction(F,orig_theta):
    """Original model.py optimizer, p clipping, and warm starts (V2 only)."""
    P=F['P'];S=F['S'];C=F['C'];y=F['y'];tt=F['tt'];lnP=F['lnP']
    theta=np.asarray(orig_theta[:4],float).copy()
    raw=np.full(len(tt),np.nan)
    bounds=[(-16,0),(-16,4),(-16,4),(0,2)]
    for t0 in range(8,F['W'],4):
        training=tt<t0
        if not training.any():continue
        pp=P[training];ss=S[training];cc=C[training]; yy=y[training]
        def loss(z):
            la=pp**z[3]*(np.exp(z[0])+np.exp(z[1])*ss)+np.exp(z[2])*cc
            pred=np.clip(-np.expm1(-la),1e-12,1-1e-9)
            return float(-(yy*np.log(pred)+(1-yy)*np.log1p(-pred)).sum()+0.05*(z[3]-1)**2)
        out=minimize(loss,theta,method='L-BFGS-B',bounds=bounds)
        theta=out.x
        block=(tt>=t0)&(tt<t0+4)
        raw[block]=-np.expm1(-P[block]**theta[3]*
                             (np.exp(theta[0])+np.exp(theta[1])*S[block])
                             -np.exp(theta[2])*C[block])
    return raw


def geo_rolling(core,F,X,ridge):
    """Train only on OTHER 30 states before t0; forecast focal states after t0."""
    ti=F['tt'];reg=F['reg']
    output={BASE_NAME:np.full(len(ti),np.nan),EXT_NAME:np.full(len(ti),np.nan)}
    history={BASE_NAME:None,EXT_NAME:None}
    coef_rows=[]
    prev_ridge=core.RIDGE
    try:
        core.RIDGE=float(ridge)
        for t0 in range(8,F['W'],4):
            tr=np.flatnonzero((ti<t0)&~reg)
            te=np.flatnonzero((ti>=t0)&(ti<t0+4)&reg)
            if len(te)==0 or F['y'][tr].sum()==0:
                continue
            for name,idx in ((BASE_NAME,[]),(EXT_NAME,list(range(X.shape[1])))):
                th=core.fit_one(tr,F,X,idx,start=history[name])
                history[name]=th
                output[name][te]=core.predict(th,F,X,idx,te)
                if name==EXT_NAME:
                    rec={'origin':int(t0),'train_first_reports':int(F['y'][tr].sum()),'ridge':float(ridge)}
                    rec.update({key:float(beta) for key,beta in zip(FEATURES,th[4:])})
                    rec['at_coefficient_bound']=int((np.abs(th[4:])>=1.499).sum())
                    coef_rows.append(rec)
            print(f'  geographic rolling origin {t0}: trained on other 30 states; predicted {len(te)} focal county-weeks',flush=True)
    finally:
        core.RIDGE=prev_ridge
    return output,pd.DataFrame(coef_rows)


def choose_ridge_before_holdout(core,F,X):
    """Select ridge using ONLY nonfocal counties in development weeks <=44.

    Training weeks 0..27; validation weeks 28..44. Static hazards for validation;
    historical surveillance covariates still use only earlier case weeks.
    """
    ti=F['tt']; nonfocal=~F['reg']
    tr=np.flatnonzero(nonfocal&(ti<28))
    val=np.flatnonzero(nonfocal&(ti>=28)&(ti<45))
    if F['y'][tr].sum()<5 or F['y'][val].sum()<3:
        raise RuntimeError('Insufficient development-period events to select ridge safely: '
                           f'{int(F["y"][tr].sum())} train, {int(F["y"][val].sum())} validation.')
    records=[]
    old=core.RIDGE
    try:
        for ridge in (0.5,5.0,25.0):
            core.RIDGE=ridge
            th=core.fit_one(tr,F,X,list(range(X.shape[1])))
            p=core.predict(th,F,X,list(range(X.shape[1])),val)
            yy=F['y'][val]
            score=log_loss(yy,np.clip(p,1e-12,1-1e-9),labels=[0,1])
            records.append({'ridge':ridge,'dev_nll_per_countyweek':float(score),
                            'n_dev_events':int(yy.sum()),'n_fit_events':int(F['y'][tr].sum()),
                            'coefficients_at_bounds':int((np.abs(th[4:])>=1.499).sum())})
            print(f'  development-only ridge {ridge:g}: validation log loss {score:.8f}',flush=True)
    finally:
        core.RIDGE=old
    ranks=pd.DataFrame(records).sort_values(['dev_nll_per_countyweek','ridge'])
    return float(ranks.iloc[0].ridge),pd.DataFrame(records)


def compare(F, predictions, tie, selected_weeks, periods, out):
    rows=[]
    for name,(lo,hi) in periods.items():
        region=F['reg']&(F['tt']>=lo)&(F['tt']<=hi)
        b=weekly(F,predictions[BASE_NAME],region,tie)
        x=weekly(F,predictions[EXT_NAME],region,tie)
        bb=summarize_weekly(b);xx=summarize_weekly(x)
        if bb['events']!=xx['events']:
            raise RuntimeError('Different evaluation events between models')
        comp=bootstrap_diffs(b,x) if bb['events']>0 else {}
        for model,w,metrics in ((BASE_NAME,b,bb),(EXT_NAME,x,xx)):
            met=outcome_metrics(F,predictions[model],region)
            rows.append({'period':name,'model':model,'weeks':len(w),
                         **metrics,**met,'ridge':selected_weeks})
        if bb['events']:
            msg=f'{name}: {bb["events"]} events; top10 baseline {bb["top10_hits"]}/{bb["events"]} vs expanded {xx["top10_hits"]}/{xx["events"]}; top25 {bb["top25_hits"]} vs {xx["top25_hits"]}; diff {comp["delta10_pp"]:+.2f}pp (95% simultaneous {comp["simultaneous10"]})'
        else:
            msg=f'{name}: no first reports available, no performance estimate.'
        print(msg,flush=True)
        (out/f'{name}_bootstrap.json').write_text(json.dumps({'period':name, **comp}, indent=2),encoding='utf-8')
        a=b.rename(columns={'top10_hits':'baseline10','top25_hits':'baseline25'})
        t=a.merge(x[['week','top10_hits','top25_hits']],on='week',validate='one_to_one')
        t.rename(columns={'top10_hits':'extended10','top25_hits':'extended25'},inplace=True)
        t.to_csv(out/f'{name}_weekly.csv',index=False)
    return pd.DataFrame(rows)


def diagnostic_weeks(F,pred_old,pred_reproduced,tie,out,report):
    hold=(F['tt']>=45)&(F['tt']<92)
    ws_old=weekly(F,pred_old,hold,tie)
    ws_re=weekly(F,pred_reproduced,hold,tie)
    cmp=ws_old.merge(ws_re,on=['week','at_risk','events'],suffixes=('_saved','_reproduced'),validate='one_to_one')
    cmp['delta10']=cmp.top10_hits_reproduced-cmp.top10_hits_saved
    cmp['delta25']=cmp.top25_hits_reproduced-cmp.top25_hits_saved
    cmp.to_csv(out/'original_baseline_exact_reproduction.csv',index=False)
    emit('Original saved V2 hits: '+str(summarize_weekly(ws_old)),report)
    emit('Reproduced original-method V2 hits: '+str(summarize_weekly(ws_re)),report)
    bad=cmp[(cmp.delta10!=0)|(cmp.delta25!=0)]
    emit('Weeks still differing after original optimization reconstruction: '+str(bad.week.tolist()),report)
    if not bad.empty:emit(bad[['week','events','delta10','delta25']].to_string(index=False),report)
    audit=[]
    for w in sorted(set([53,83]+bad.week.tolist())):
        idx=np.flatnonzero(hold&(F['tt']==w))
        if not len(idx):continue
        k10=max(1,int(np.ceil(.1*len(idx))));k25=max(1,int(np.ceil(.25*len(idx))))
        rank_old=np.lexsort((tie[idx],-pred_old[idx]));rank_new=np.lexsort((tie[idx],-pred_reproduced[idx]))
        oldpos=np.empty(len(idx),int);oldpos[rank_old]=np.arange(1,len(idx)+1)
        newpos=np.empty(len(idx),int);newpos[rank_new]=np.arange(1,len(idx)+1)
        for m,j in enumerate(idx):
            if F['y'][j] or ((oldpos[m]<=k25)!=(newpos[m]<=k25)) or ((oldpos[m]<=k10)!=(newpos[m]<=k10)):
                audit.append({'week':int(w),'county_index':int(F['ii'][j]),'reported_first':int(F['y'][j]),
                              'original_rank':int(oldpos[m]),'reproduced_rank':int(newpos[m]),
                              'original_probability':float(pred_old[j]),
                              'reproduced_probability':float(pred_reproduced[j]),
                              'top10_count':k10,'top25_count':k25})
    pd.DataFrame(audit).to_csv(out/'baseline_boundary_counties_weeks53_83.csv',index=False)
    return bad.empty


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root',default='.')
    ap.add_argument('--tag',default='ks_latest')
    args=ap.parse_args()
    root=Path(args.project_root).resolve()
    sys.path.insert(0,str(root/'code'))
    try:import acs_dgpcs_forward_holdout as core
    except ImportError as exc:raise RuntimeError('Put original acs_dgpcs_forward_holdout.py in project/code.') from exc
    out=root/'final_acs_svi_validation';out.mkdir(parents=True,exist_ok=True)
    report=[]
    emit('FINAL ACS/SVI VALIDATION — diagnostic + held-out-geography rolling tests',report)
    emit('Project: '+str(root),report)
    F,X,ends,c=load_inputs(root,args.tag,core)
    pred_old,tie,h,init=load_saved_baseline(root,args.tag,F)
    emit(f'Panel: {len(c)} counties, {F["W"]} target weeks; 13 fixed pre-outbreak predictors.',report)
    emit('Reference hyperparameters from saved V2: '+str(h),report)
    emit('1) EXACT BASELINE REPRODUCTION',report)
    raw=legacy_baseline_reproduction(F,init)
    reproduce=core.historical_recalibrate(F,raw)
    matches=diagnostic_weeks(F,pred_old,reproduce,tie,out,report)
    emit('Exact original baseline reproduction matched: '+str(matches),report)
    if not matches:
        emit('CAUTION: inspect baseline_boundary_counties_weeks53_83.csv; neither the current ACS baseline nor its changes can be called an exact replication.',report)
    emit('\n2) SELECT RIDGE ON DEVELOPMENT DATA ONLY (non-TX/NM/KS counties, weeks 0-44)',report)
    ridge,pen=choose_ridge_before_holdout(core,F,X)
    pen.to_csv(out/'development_only_ridge_selection.csv',index=False)
    emit('Locked ridge after development-only validation: '+str(ridge),report)
    emit('\n3) ROLLING SPATIAL TRANSFER (fit only OTHER 30 STATES using earlier weeks; predict TX/NM/KS)',report)
    preds,coefs=geo_rolling(core,F,X,ridge)
    coefs.to_csv(out/'rolling_acs_svi_coefficients.csv',index=False)
    periods={'geo_transfer_all_weeks':(8,91),'geo_transfer_development':(8,44),
             'geo_transfer_post_development':(45,91),
             'geo_transfer_later_weeks':(68,91)}
    table=compare(F,preds,tie,ridge,periods,out)
    emit('\n4) STRICT GEOGRAPHY + TIME TEST: train only other states through week 44; predict TX/NM/KS in weeks 45..91 with fixed coefficients',report)
    tr=np.flatnonzero((~F['reg'])&(F['tt']<45))
    te=np.flatnonzero(F['reg']&(F['tt']>=45)&(F['tt']<=91))
    fixed={}
    old_ridge=core.RIDGE
    try:
        core.RIDGE=ridge
        for name, idx in ((BASE_NAME,[]),(EXT_NAME,list(range(X.shape[1])))):
            theta=core.fit_one(tr,F,X,idx)
            p=np.full(len(F['tt']),np.nan)
            p[te]=core.predict(theta,F,X,idx,te)
            fixed[name]=p
    finally:
        core.RIDGE=old_ridge
    fixed_metrics=compare(F,fixed,tie,ridge,{'strict_geography_and_time':(45,91)},out)
    fixed_metrics.to_csv(out/'STRICT_geography_time_metrics.csv',index=False)
    emit('Strict geo + time holdout results:',report)
    emit(fixed_metrics[['period','model','events','top10_hits','top25_hits','AUC','logloss','Brier']].to_string(index=False),report)
    table.to_csv(out/'FINAL_geographic_transfer_metrics.csv',index=False)
    emit('Rolling geographic-transfer performance:',report)
    emit(table[['period','model','events','top10_hits','top25_hits','AUC','logloss','Brier']].to_string(index=False),report)
    if len(coefs):
        absval=coefs[FEATURES].abs()
        emit(f'Complexity: {len(FEATURES)} added coefficients; median absolute coefficient per origin {float(absval.median().median()):.3g}; fraction at +/-1.5 bounds {float((absval>=1.499).mean().mean()):.3f}.',report)
        coef_summary=pd.DataFrame({'feature':FEATURES,
                                   'median_abs_coefficient':absval.median().to_numpy(),
                                   'fraction_coefficients_positive':(coefs[FEATURES]>0).mean().to_numpy(),
                                   'fraction_at_bound':(absval>=1.499).mean().to_numpy()})
        coef_summary.to_csv(out/'ACS_SVI_coefficient_stability.csv',index=False)
    selected_path=root/'acs_dgpcs_audit'/'robustness_checks'/'Selection_adjusted_capture_comparisons.csv'
    if selected_path.exists():
        previous=pd.read_csv(selected_path)
        focus=previous[(previous['baseline']=='Original saved model V2')&
                       (previous['model']=='ALL ACS + SVI jointly')]
        if len(focus):
            emit('\nPrevious exploratory 32-comparison-adjusted national holdout intervals (from prior run):',report)
            emit(focus[['threshold','delta_capture_pp','ci95_simultaneous_low','ci95_simultaneous_high']].to_string(index=False),report)
    emit('\n5) INTERPRETATION / INDEPENDENCE',report)
    emit('These are retrospective geographic-transfer tests with pre-week refitting. Model parameters were never estimated from TX/NM/KS outcomes in this test; time-varying exposures can include their previously reported cases.',report)
    emit('The ACS+SVI model was originally noticed after reviewing the national forward holdout, and TX/NM/KS were also used previously in geographic validation. These tests are therefore meaningful robustness evidence, NOT independent confirmation.',report)
    emit('A genuinely untouched confirmatory evaluation requires new outbreak periods or a previously unexamined geography. No current historical script can manufacture such data.',report)
    emit('Report both improvements and failures, and do not replace manuscript reference results solely from these exploratory tests.',report)
    (out/'FINAL_REPORT.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\nCOMPLETE. Read: '+str(out/'FINAL_REPORT.txt'),flush=True)


if __name__=='__main__':
    main()
