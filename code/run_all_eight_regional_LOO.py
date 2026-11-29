#!/usr/bin/env python3
"""All EIGHT DG+PCS model combinations x FIVE geographic LOO folds.
"""
from __future__ import annotations
import sys, json, math, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

# User controls
VACCINATION_PERIOD = '2018-2019'
START_WEEK, LAST_WEEK = 8, 91
WINDOWS = ((8,91),(45,91))
RIDGE_VAX_ONLY = .5
BOOT_REPS = 1000
RANDOM_SEED = 20261117

# (include 6 ACS/SVI, MCS, vaccination)
SPECS = [
    ('DG+PCS', False, False, False),
    ('DG+PCS + ACS/SVI', True, False, False),
    ('DG+PCS + MCS', False, True, False),
    ('DG+PCS + ACS/SVI + MCS', True, True, False),
    ('DG+PCS + vaccination', False, False, True),
    ('DG+PCS + ACS/SVI + vaccination', True, False, True),
    ('DG+PCS + MCS + vaccination', False, True, True),
    ('DG+PCS + ACS/SVI + MCS + vaccination', True, True, True),
]


def project_root():
    start=Path(__file__).resolve().parent
    for p in (start,*start.parents,Path.cwd(),*Path.cwd().parents):
        if (p/'ks_latest'/'c.pkl').is_file() and (p/'code'/'acs_dgpcs_forward_holdout.py').is_file():
            return p
    raise FileNotFoundError('Cannot find MeaslesUS root: expected ks_latest/c.pkl and code/acs_dgpcs_forward_holdout.py')


def saved_structures(root):
    files=list(root.glob('regional_reduced6_leave_one_out_2026*/regional_reduced6_selected_structures.csv'))
    files += list(root.glob('regional_reduced6_selected_structures.csv'))
    files=sorted(set(files),key=lambda p:p.stat().st_mtime,reverse=True)
    for file in files:
        df=pd.read_csv(file)
        required={(r,'held_out',m) for r in ('TX/NM/KS','West','South','Midwest','Northeast') for m in ('baseline','reduced6')}
        required |= {('ALL','included',m) for m in ('baseline','reduced6')}
        available=set(map(tuple,df[['region','geography','model']].itertuples(index=False,name=None)))
        if required <= available:
            if df[['region','geography','model']].duplicated().any():
                continue
            return df,file
    raise FileNotFoundError('Cannot find complete development-selected structural results. '
        'Expected a regional_reduced6_leave_one_out_2026* folder containing '
        'regional_reduced6_selected_structures.csv with ALL included and five held-out folds. '
        'Run code/RUN_ME_regional_reduced6_week44.py first, or copy that CSV into MeaslesUS root.')


def choose_structure(saved,region,geo,acs):
    arm='reduced6' if acs else 'baseline'
    row=saved[(saved.region==region)&(saved.geography==geo)&(saved.model==arm)]
    if len(row)!=1: raise ValueError(f'Missing unique structure: {region}/{geo}/{arm}')
    a=row.iloc[0]
    return (float(a.gamma),float(a.tau),float(a.a),float(a.rho_km)),float(a.ridge) if acs else RIDGE_VAX_ONLY


def fit(F, X, M, train, acs, mobility, vaccination, ridge, warm=None):
    features=list(range(6)) if acs else []
    if vaccination: features.append(6)
    x=X[F['ii'][train]][:,features] if features else np.empty((len(train),0))
    P, lnP, S, C, y = (F[key][train] for key in ('P','lnP','S','C','y'))
    m=M[train]
    bounds=[(-16.,0.),(-16.,4.),(-16.,4.)]
    init=[-9.,-5.,-5.]
    if mobility:
        bounds.append((-16.,4.));init.append(-5.)
    bounds.append((0.,2.));init.append(.6)
    bounds.extend([(-1.5,1.5)]*len(features));init.extend([0.]*len(features))
    x0=np.asarray(warm if warm is not None else init,dtype=float)
    if len(x0)!=len(bounds): raise ValueError('Incorrect initial coefficient length')

    def loss(theta):
        lm,ld,lc=theta[:3]
        j=3
        if mobility: lmob=theta[j]; j+=1
        alpha=theta[j]; beta=theta[j+1:]
        pop=P**alpha
        tmu=pop*np.exp(lm)
        tdg=pop*np.exp(ld)*S
        tpcs=np.exp(lc)*C
        tmob=np.exp(lmob)*m if mobility else np.zeros_like(P)
        h=tmu+tdg+tpcs+tmob
        mult=np.exp(np.clip(x@beta,-20,20)) if features else np.ones_like(P)
        lam=np.maximum(h*mult,1e-12)
        positives=y>0
        val=float(lam[~positives].sum()-np.log(-np.expm1(-lam[positives])).sum()
                  + .05*(alpha-1)**2 + ridge*(beta@beta))
        dldlam=np.ones(len(y))
        dldlam[positives]=-1/np.expm1(np.minimum(lam[positives],100.))
        deriv=[tmu*mult,tdg*mult,tpcs*mult]
        if mobility: deriv.append(tmob*mult)
        deriv.append((tmu+tdg)*lnP*mult)
        if features: deriv.extend((lam[:,None]*x).T)
        grad=np.asarray(deriv)@dldlam
        grad[j]+=.1*(alpha-1)
        if features: grad[j+1:]+=2*ridge*beta
        return val,grad

    res=minimize(loss,x0,jac=True,method='L-BFGS-B',bounds=bounds,
                 options={'maxiter':200,'ftol':1e-9})
    if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
        raise RuntimeError('Nonfinite optimizer solution')
    if not res.success: warnings.warn(f'Optimizer: {res.message}')
    return res.x


def predict(F,X,M,indices,theta,acs,mobility,vaccination):
    lm,ld,lc=theta[:3]
    j=3
    if mobility: lmob=theta[j];j+=1
    alpha=theta[j];beta=theta[j+1:]
    h=F['P'][indices]**alpha*(np.exp(lm)+np.exp(ld)*F['S'][indices])+np.exp(lc)*F['C'][indices]
    if mobility: h+=np.exp(lmob)*M[indices]
    features=list(range(6)) if acs else []
    if vaccination: features.append(6)
    if features:
        h=h*np.exp(np.clip(X[F['ii'][indices]][:,features]@beta,-20,20))
    return -np.expm1(-np.maximum(h,1e-12))


def forecast(F,X,M,allowed,target,settings,ridge,spec,region,geography):
    name,acs,mobility,vax=spec
    p=np.full(len(F['tt']),np.nan,dtype=float)
    coefficients=[]; previous=None
    ii=F['ii'];tt=F['tt'];y=F['y']
    permitted=allowed[ii]
    targets=target[ii]
    for week in range(START_WEEK,LAST_WEEK+1):
        tr=np.flatnonzero(permitted & (tt<week))
        te=np.flatnonzero(targets & (tt==week))
        if len(te)==0: raise ValueError(f'No evaluated counties: {region}/{week}')
        if y[tr].sum()==0: raise ValueError(f'No historical cases: {region}/{geography}/{week}')
        if geography=='held_out' and np.any(target[ii[tr]]):
            raise AssertionError('Held-out outcomes leaked into coefficient fitting')
        previous=fit(F,X,M,tr,acs,mobility,vax,ridge,warm=previous)
        p[te]=predict(F,X,M,te,previous,acs,mobility,vax)
        row={'region':region,'geography':geography,'model':name,'week':week,
             'ridge':ridge,'fit_events':int(y[tr].sum()),'training_rows':int(len(tr))}
        row.update({f'theta_{k}':float(z) for k,z in enumerate(previous)})
        coefficients.append(row)
        if week==8 or (week+1)%20==0 or week==91:
            print(f'    week {week}, training events {int(y[tr].sum())}',flush=True)
    return p,coefficients


def evaluate(F,p,mask,ties,region,geography,name,lo,hi):
    ii=F['ii'];tt=F['tt'];y=F['y']
    weekly=[]
    for t in range(lo,hi+1):
        idx=np.flatnonzero(mask[ii]&(tt==t))
        if len(idx)==0 or not np.isfinite(p[idx]).all():
            raise RuntimeError(f'Incomplete predictions for {region}/{geography}/{name}/{t}')
        order=idx[np.lexsort((ties[idx],-p[idx]))]
        n=len(order);yy=y[order]
        weekly.append({'region':region,'geography':geography,'model':name,'window':f'{lo}-{hi}',
                       'week':t,'eligible':n,'events':int(yy.sum()),
                       'hit10':int(yy[:math.ceil(n*.1)].sum()),
                       'hit25':int(yy[:math.ceil(n*.25)].sum())})
    ws=pd.DataFrame(weekly)
    ev=int(ws.events.sum())
    subset=mask[ii]&(tt>=lo)&(tt<=hi)
    auc=float(roc_auc_score(y[subset],p[subset])) if np.unique(y[subset]).size==2 else np.nan
    result={'region':region,'geography':geography,'model':name,'window':f'{lo}-{hi}',
            'events':ev,'county_weeks':int(subset.sum()),'hit10':int(ws.hit10.sum()),
            'hit25':int(ws.hit25.sum()),'capture10':100*ws.hit10.sum()/ev,
            'capture25':100*ws.hit25.sum()/ev,'auc':auc}
    return result,weekly


def delta_ci(a,b,seed):
    a=a.sort_values('week');b=b.sort_values('week')
    if not np.array_equal(a.week,b.week) or not np.array_equal(a.events,b.events):
        raise ValueError('Weekly comparison has different outcomes')
    rng=np.random.default_rng(seed)
    indices=rng.integers(0,len(a),size=(BOOT_REPS,len(a)))
    den=a.events.to_numpy()[indices].sum(axis=1)
    output={}
    for h in ('hit10','hit25'):
        diff=(b[h].to_numpy()-a[h].to_numpy())[indices].sum(axis=1)
        vals=np.divide(100*diff,den,out=np.full(len(den),np.nan),where=den>0)
        low,high=np.nanpercentile(vals,[2.5,97.5])
        output[f'delta_{h}_ci_low']=float(low)
        output[f'delta_{h}_ci_high']=float(high)
    return output


def main():
    root=project_root();sys.path.insert(0,str(root/'code'))
    import region_leave_one_out_full as regional
    import run_figure2_seven_models as fig2
    import measles_vaccination_fixed as vax
    core=regional.load_core(root)
    c,cw,D,ends,F=regional.panel_and_baseline(root,'ks_latest',core)
    structures,structures_path=saved_structures(root)
    acs,acs_path=fig2.load_six(root,c)
    mobility,mob_path=fig2.load_mcs(root,c,cw)
    M=np.asarray(mobility[F['ii'],F['tt']],dtype=float)
    raw_vax,vax_source_audit=vax.load_vaccination(root/'vaxrates_counties.csv',VACCINATION_PERIOD)
    joined=c[['fips']].merge(raw_vax[['fips','vaccination_coverage']],on='fips',how='left',validate='one_to_one')
    rates=joined.vaccination_coverage.to_numpy(float)
    if not np.isfinite(rates).any():raise ValueError('No matching vaccination values')
    print(f'Vaccination observed: {np.isfinite(rates).sum()} / {len(rates)} counties',flush=True)
    bank=regional.ExposureBank(c,cw,D)
    ties=np.random.default_rng(1).random(len(F['tt']))
    out=root/f'all_eight_regional_LOO_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    out.mkdir(parents=True,exist_ok=False)
    print('OUTPUT:',out,flush=True)
    metrics=[];weeks=[];coefs=[];pairs=[];predictions=[];scaling=[]
    windows={};national_predictions={}

    def features_for_allowed(allowed,region,geo):
        # ACS cache was previously standardized nationally; restandardize on
        # the permitted training counties, as in original regional_reduced6.
        Z=regional_acs_standardize(acs,allowed)
        # The vaccination preprocessing matches original (median impute +
        # winsorize 1/99 + z-score) but computes all statistics on permitted
        # geography so held-out counties contribute no scaling information.
        observed=rates[allowed & np.isfinite(rates)]
        if len(observed)==0: raise ValueError(f'No valid vaccination data for {region}/{geo}')
        med=float(np.median(observed))
        filled=np.where(np.isfinite(rates),rates,med)
        lo,hi=np.percentile(filled[allowed],[1,99])
        clipped=np.clip(filled,lo,hi)
        mu=float(clipped[allowed].mean());sd=float(clipped[allowed].std())
        if sd<=1e-12: raise ValueError(f'No vaccine variation for {region}/{geo}')
        zv=(clipped-mu)/sd
        scaling.append({'region':region,'geography':geo,'training_counties':int(allowed.sum()),
                        'training_vax_observed':int(np.isfinite(rates[allowed]).sum()),
                        'vax_median':med,'vax_winsor_lo':float(lo),'vax_winsor_hi':float(hi),
                        'vax_scaling_mean':mu,'vax_scaling_sd':sd})
        return np.column_stack([Z,zv])

    all_counties=np.ones(len(c),bool)
    national_X=features_for_allowed(all_counties,'ALL','included')
    for k,spec in enumerate(SPECS,1):
        name,acs_on,mob_on,vax_on=spec
        settings,ridge=choose_structure(structures,'ALL','included',acs_on)
        print(f'\nNATIONAL [{k}/{len(SPECS)}]: {name} structure={settings} ridge={ridge}',flush=True)
        attached=bank.attach(F,settings)
        p,rows=forecast(attached,national_X,M,all_counties,all_counties,settings,ridge,spec,'ALL','included')
        national_predictions[name]=p
        coefs.extend(rows)

    for region in regional.REGIONS:
        target=c.state.isin(regional.REGIONS[region]).to_numpy(bool)
        allowed=~target
        Xout=features_for_allowed(allowed,region,'held_out')
        regional_predictions={}
        print('\n========== REGION:',region,'==========',flush=True)
        for k,spec in enumerate(SPECS,1):
            name,acs_on,mob_on,vax_on=spec
            settings,ridge=choose_structure(structures,region,'held_out',acs_on)
            print(f'  HELD-OUT [{k}/8]: {name} structure={settings} ridge={ridge}',flush=True)
            Fout=bank.attach(F,settings)
            p,rows=forecast(Fout,Xout,M,allowed,target,settings,ridge,spec,region,'held_out')
            coefs.extend(rows)
            regional_predictions[name]=p
        for spec in SPECS:
            name=spec[0]
            for geo,p in (('included',national_predictions[name]),('held_out',regional_predictions[name])):
                for lo,hi in WINDOWS:
                    m,w=evaluate(F,p,target,ties,region,geo,name,lo,hi)
                    metrics.append(m);weeks.extend(w)
            eval_rows=np.flatnonzero(target[F['ii']]&(F['tt']>=START_WEEK))
            predictions.append(pd.DataFrame({'region':region,'model':name,
                  'fips':c.fips.iloc[F['ii'][eval_rows]].to_numpy(),
                  'week':F['tt'][eval_rows],'event':F['y'][eval_rows],
                  'included_raw':national_predictions[name][eval_rows],
                  'held_out_raw':regional_predictions[name][eval_rows]}))

        # Matched sensitivity vs BASELINE and incremental paired covariate effects
        relevant={s[0]:(s[1],s[2],s[3]) for s in SPECS}
        for geo in ('included','held_out'):
            for lo,hi in WINDOWS:
                selected={(m['model']):m for m in metrics if m['region']==region and m['geography']==geo and m['window']==f'{lo}-{hi}'}
                for new in SPECS[1:]:
                    new_name=new[0]
                    old_name='DG+PCS'
                    for field,old_spec in [('vaccination', (new[1],new[2],False)),
                                            ('mobility',(new[1],False,new[3])),
                                            ('acs_svi',(False,new[2],new[3]))]:
                        if (field=='vaccination' and not new[3]) or (field=='mobility' and not new[2]) or (field=='acs_svi' and not new[1]):
                            continue
                        comparator=next(item[0] for item in SPECS if item[1:]==old_spec)
                        for first,contrast in ((old_name,'vs_baseline'),(comparator,f'incremental_{field}')):
                            a=selected[first];b=selected[new_name]
                            if a['events']!=b['events']:raise AssertionError('Unmatched regional outcomes')
                            wa=pd.DataFrame([w for w in weeks if w['region']==region and w['geography']==geo and w['window']==f'{lo}-{hi}' and w['model']==first])
                            wb=pd.DataFrame([w for w in weeks if w['region']==region and w['geography']==geo and w['window']==f'{lo}-{hi}' and w['model']==new_name])
                            pairs.append({'region':region,'geography':geo,'window':f'{lo}-{hi}',
                                          'contrast':contrast,'model_a':first,'model_b':new_name,
                                          'events':a['events'],'delta_hit10':b['hit10']-a['hit10'],
                                          'delta_hit25':b['hit25']-a['hit25'],
                                          'delta_capture10':b['capture10']-a['capture10'],
                                          'delta_capture25':b['capture25']-a['capture25'],
                                          'delta_auc':b['auc']-a['auc'],
                                          **delta_ci(wa,wb,RANDOM_SEED+sum(map(ord,region+geo+contrast+new_name+first))+lo)})
        # Save incrementally after each fold to safeguard expensive fits.
        pd.DataFrame(metrics).to_csv(out/'eight_model_regional_metrics.csv',index=False)
        pd.DataFrame(weeks).to_csv(out/'eight_model_weekly_hits.csv',index=False)
        pd.DataFrame(pairs).to_csv(out/'eight_model_paired_differences.csv',index=False)
        pd.concat(predictions,ignore_index=True).to_csv(out/'eight_model_county_week_predictions.csv',index=False)
        pd.DataFrame(coefs).to_csv(out/'eight_model_weekly_coefficients.csv',index=False)
        pd.DataFrame(scaling).to_csv(out/'covariate_scaling_audit.csv',index=False)
        print(f'  COMPLETE {region}; checkpoint saved.',flush=True)

    params={'structure_file':str(structures_path),'acs_svi_file':str(acs_path),
        'mobility_file':str(mob_path),'vaccination_file':str(root/'vaxrates_counties.csv'),
        'vaccination_period':VACCINATION_PERIOD,'vaccination_source_audit':vax_source_audit,
        'models':[name for name,*_ in SPECS],
        'structural_choice':'inherit development-only baseline/reduced6 family settings; not independently retuned for each new arm',
        'ridge':'development-selected for ACS arms; 0.5 otherwise',
        'geography_scaling':'ACS and vaccine each standardized with only allowed training geography',
        'vaccination':'median imputation plus 1/99 winsorization, using only fitting geography',
        'outcomes':'360 first reports total, 190 first reports weeks 45-91',
        'prediction':'uncalibrated RAW; within-region top10/top25 each week',
        'target_exposures':'prior observed reports across ALL 33 states, including held-out region',
        'leakage_rule':'held-out region outcomes never fit coefficients or select structure/ridge',
        'warning':'ACS 6-feature choice was exploratory; vaccination source variable semantics need independent checking'}
    (out/'analysis_manifest.json').write_text(json.dumps(params,indent=2),encoding='utf-8')
    df=pd.DataFrame(metrics)
    summary=df[(df.geography=='held_out')&(df.window=='45-91')].copy()
    summary.to_csv(out/'PRIMARY_held_out_45_91.csv',index=False)
    print('\nPRIMARY FIVE-REGION HELD-OUT (weeks 45-91):',flush=True)
    print(summary[['region','model','events','hit10','capture10','hit25','capture25','auc']].to_string(index=False,float_format=lambda x:f'{x:.3f}'),flush=True)
    print('\nALL OUTPUTS:',out,flush=True)


def regional_acs_standardize(X,allowed):
    mu=X[allowed].mean(axis=0)
    sd=X[allowed].std(axis=0)
    sd=np.where(sd>1e-8,sd,1.0)
    return (X-mu)/sd


if __name__=='__main__':
    main()
