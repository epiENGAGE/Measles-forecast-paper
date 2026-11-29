#!/usr/bin/env python3
"""Seven-model national first-county-report comparison for Figure 2.
"""
from pathlib import Path
from datetime import datetime
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# ----------------- CONFIG -----------------
PAPER_SETTINGS = (1.5, 3.0, 0.5, 100.0)  # gamma, tau, a, rho
FEATURES = [
    'below_poverty', 'no_high_school', 'age_under18',
    'uninsured', 'noncitizen_share', 'svi_theme_4'
]
MODEL_NAMES = [
    'Population only',
    'Distance to recent cases',
    'Distance-gravity',
    'Population-distance (DG+PCS)',
    'DG+PCS + six ACS/SVI',
    'DG+PCS + mobility (MCS)',
    'DG+PCS + six ACS/SVI + MCS',
]
START_WEEK = 8
HOLDOUT_WEEK = 45
END_WEEK = 91
RIDGE = 0.5
BOOT_REPS = 2000
SEED = 20261117


def find_project():
    candidates = [Path.cwd()]
    if '__file__' in globals():
        candidates.insert(0, Path(__file__).resolve().parent)
    for start in candidates:
        for root in (start, *start.parents):
            if (root/'ks_latest'/'c.pkl').is_file() and \
               (root/'code'/'acs_dgpcs_forward_holdout.py').is_file():
                return root
    raise FileNotFoundError('Cannot locate MeaslesUS root: expected ks_latest/c.pkl and code/acs_dgpcs_forward_holdout.py')


def load_six(root, counties):
    path = root/'acs_dgpcs_audit'/'ACS_model_covariates_standardized.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing ORIGINAL ACS/SVI cache: {path}')
    df = pd.read_csv(path, dtype={'fips': str})
    df['fips'] = df['fips'].str.replace(r'\.0$', '', regex=True).str.zfill(5)
    cols = [x+'_standardized' for x in FEATURES]
    missing = [x for x in ['fips']+cols if x not in df.columns]
    if missing:
        raise ValueError(f'Missing six-variable data columns: {missing}')
    if df.fips.duplicated().any():
        raise ValueError('Duplicated ACS/SVI FIPS entries')
    merged = counties[['fips']].merge(df[['fips']+cols], on='fips', how='left', validate='one_to_one')
    X = merged[cols].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError('Missing/nonfinite six-variable covariates after FIPS alignment')
    return X, path


def load_mcs(root, counties, cw):
    """Reproduce mobility_2x2.py MCS: origin-row shares including diagonal
    in the denominator, but diagonal removed before exposure multiplication.
    """
    path = root/'county_od_2024-10-07.csv.gz'
    if not path.is_file():
        raise FileNotFoundError(f'Missing ORIGINAL mobility OD file: {path}')
    required = ['origin_county', 'destination_county', 'estimated_weekly_visits']
    mob = pd.read_csv(path, usecols=required,
                      dtype={'origin_county': str, 'destination_county': str})
    for col in ('origin_county', 'destination_county'):
        mob[col] = mob[col].str.replace(r'\.0$', '', regex=True).str.zfill(5)
    idx = {f: k for k, f in enumerate(counties.fips.astype(str).str.zfill(5))}
    oi = mob.origin_county.map(idx)
    dj = mob.destination_county.map(idx)
    flow = pd.to_numeric(mob.estimated_weekly_visits, errors='coerce').fillna(0.)
    keep = oi.notna() & dj.notna() & (flow > 0)
    if not keep.any():
        raise RuntimeError('Mobility file contains no OD trips between analytic-panel counties')
    n, W = cw.shape
    od = csr_matrix((flow[keep].to_numpy(float),
                     (oi[keep].astype(int).to_numpy(), dj[keep].astype(int).to_numpy())),
                    shape=(n,n))
    od.sum_duplicates()
    tot = np.asarray(od.sum(axis=1)).ravel()
    inv = np.divide(1., tot, out=np.zeros_like(tot), where=tot>0)
    prob = od.multiply(inv[:,None]).tocsr()
    prob.setdiag(0.0)
    prob.eliminate_zeros()
    recent = np.zeros((n,W),dtype=float)
    tau = PAPER_SETTINGS[1]
    for delay in range(1,9):
        recent[:,delay:] += cw[:,:-delay] * np.exp(-(delay-1)/tau)
    mcs = (prob.T @ recent).astype(np.float32)
    represented = int(np.sum(tot>0))
    print(f'MCS: {prob.nnz:,} nonzero cross-county links; {represented:,}/{n} source counties with trips',flush=True)
    return mcs, path


def hazard_and_derivatives(theta, P, lnP, S, C, M, X, has_pcs, has_mcs, has_six):
    """Return hazard, its derivatives wrt theta, and penalty.
    Layout: log(mu), log(kDG), [log(kPCS)], [log(kMCS)], alpha, [six betas].
    """
    k = 0
    lm, ld = theta[k:k+2]; k += 2
    lc = theta[k] if has_pcs else None
    if has_pcs: k += 1
    lmob = theta[k] if has_mcs else None
    if has_mcs: k += 1
    alpha = theta[k]; k+=1
    beta = theta[k:] if has_six else np.zeros(0)

    popalpha = P**alpha
    term_mu = popalpha * np.exp(lm)
    term_dg = popalpha * np.exp(ld) * S
    term_pcs = np.exp(lc) * C if has_pcs else np.zeros_like(P)
    term_mob = np.exp(lmob) * M if has_mcs else np.zeros_like(P)
    base = term_mu + term_dg + term_pcs + term_mob
    multiplier = np.exp(np.clip(X @ beta, -20, 20)) if has_six else np.ones_like(P)
    lam = np.maximum(base * multiplier, 1e-12)
    deriv = [term_mu*multiplier, term_dg*multiplier]
    if has_pcs: deriv.append(term_pcs*multiplier)
    if has_mcs: deriv.append(term_mob*multiplier)
    deriv.append((term_mu+term_dg)*lnP*multiplier)
    if has_six:
        deriv.extend((lam[:,None]*X).T)
    penalty = 0.05*(alpha-1)**2 + (RIDGE*np.sum(beta**2) if has_six else 0.)
    grad_penalty = np.zeros(len(theta))
    grad_penalty[2+int(has_pcs)+int(has_mcs)] = 0.1*(alpha-1)
    if has_six: grad_penalty[-6:] = 2*RIDGE*beta
    return lam, np.asarray(deriv), penalty, grad_penalty


def fit_custom(F, X, M, train, has_pcs, has_mcs, has_six, start=None):
    names = [(-16., 0.), (-16., 4.)]
    if has_pcs: names += [(-16., 4.)]
    if has_mcs: names += [(-16., 4.)]
    names += [(0., 2.)]
    if has_six: names += [(-1.5, 1.5)]*6
    defaults = [-9., -5.]
    if has_pcs: defaults.append(-5.)
    if has_mcs: defaults.append(-5.)
    defaults.append(0.6)
    if has_six: defaults += [0.]*6
    x0 = np.asarray(defaults if start is None else start, dtype=float)
    P, lnP, S, C, y = (F[z][train] for z in ('P','lnP','S','C','y'))
    mob = M[train]
    cov = X[F['ii'][train]] if has_six else np.zeros((len(train),0))

    def objective(theta):
        lam, dlam, penalty, gp = hazard_and_derivatives(
            theta, P, lnP, S, C, mob, cov, has_pcs, has_mcs, has_six)
        pos = y > 0
        val = float(lam[~pos].sum() - np.log(-np.expm1(-lam[pos])).sum() + penalty)
        dldlam = np.ones(len(lam))
        dldlam[pos] = -1.0/np.expm1(np.minimum(lam[pos],100.))
        grad = dlam @ dldlam + gp
        return val, grad

    opt = minimize(objective,x0,jac=True,method='L-BFGS-B',bounds=names,
                   options={'maxiter':200,'ftol':1e-9})
    if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
        raise RuntimeError('Nonfinite optimizer result')
    if not opt.success:
        warnings.warn(f'Optimization: {opt.message}')
    return opt.x


def predict_custom(F,X,M,ix,theta,has_pcs,has_mcs,has_six):
    cov = X[F['ii'][ix]] if has_six else np.zeros((len(ix),0))
    lam,_,_,_=hazard_and_derivatives(theta,F['P'][ix],F['lnP'][ix],F['S'][ix],
                                    F['C'][ix],M[ix],cov,has_pcs,has_mcs,has_six)
    return -np.expm1(-lam)


def nearest_recent(F,cw,D):
    """Match the original model.py benchmark: last 3 completed weeks."""
    n,W=cw.shape
    cum=np.concatenate([np.zeros((n,1)),np.cumsum(cw,axis=1)],axis=1)
    d=np.full(len(F['tt']),3000.,dtype=float)
    for t in range(1,W):
        idx=np.flatnonzero(F['tt']==t)
        sources=np.flatnonzero(cum[:,t]-cum[:,max(0,t-3)]>0)
        if len(sources):
            dist=np.asarray(D[np.ix_(F['ii'][idx],sources)],dtype=float).copy()
            dist[dist==0]=np.inf
            d[idx]=dist.min(axis=1)
    return -d


def score(F,p,lo,hi,ties,B=BOOT_REPS,seed=SEED):
    t=F['tt']; y=F['y']
    mask=(t>=lo)&(t<=hi)
    if not np.isfinite(p[mask]).all():
        raise RuntimeError('Missing/nonfinite predictions in evaluation window')
    weekly=[]
    for w in range(lo,hi+1):
        idx=np.flatnonzero(t==w)
        order=np.lexsort((ties[idx],-p[idx]))
        n=len(idx)
        yy=y[idx][order]
        weekly.append([w,n,int(yy.sum()),int(yy[:max(1,int(np.ceil(.10*n)))].sum()),
                       int(yy[:max(1,int(np.ceil(.25*n)))].sum())])
    ws=np.asarray(weekly,dtype=int)
    events=int(ws[:,2].sum())
    h10=int(ws[:,3].sum());h25=int(ws[:,4].sum())
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(ws),size=(B,len(ws)))
    sums=ws[draws].sum(axis=1)
    good=sums[:,2]>0
    caps10=100*sums[good,3]/sums[good,2]
    caps25=100*sums[good,4]/sums[good,2]
    output=dict(events=events, hit10=h10, hit25=h25,
                capture10=100*h10/events, capture25=100*h25/events,
                capture10_ci_low=np.quantile(caps10,.025),capture10_ci_high=np.quantile(caps10,.975),
                capture25_ci_low=np.quantile(caps25,.025),capture25_ci_high=np.quantile(caps25,.975),
                auc=float(roc_auc_score(y[mask],p[mask])),
                county_weeks=int(mask.sum()))
    return output,ws


def main():
    root=find_project()
    sys.path.insert(0,str(root/'code'))
    import acs_dgpcs_forward_holdout as core
    assert tuple(float(x) for x in (core.GAMMA,core.TAU,core.POP_EXPONENT,core.RHO_KM)) == PAPER_SETTINGS
    c,cw,D,ends=core.load_panel(root,'ks_latest')
    F=core.construct_rows(c,cw,D)
    F['S']=F['S'].astype(np.float32).astype(float)
    F['C']=F['C'].astype(np.float32).astype(float)
    if (len(c),cw.shape[1],int(F['y'].sum()),int(F['y'][F['tt']>=45].sum())) != (2153,92,360,190):
        raise RuntimeError('Panel differs from manuscript (2153 counties / 92 weeks / 360 events / 190 holdout events)')
    X,acs_path=load_six(root,c)
    mcs_matrix,mob_path=load_mcs(root,c,cw)
    mob=mcs_matrix[F['ii'],F['tt']].astype(float)
    near=nearest_recent(F,cw,D)
    tie=np.random.default_rng(1).random(len(F['tt']))
    print('Data loaded. 33-state national weekly fitting, weeks 8-91.',flush=True)

    output=root/f'figure2_seven_models_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    output.mkdir(parents=True,exist_ok=False)
    print('OUTPUT:',output,flush=True)
    preds={
        MODEL_NAMES[0]:F['P'].copy(),
        MODEL_NAMES[1]:near,
    }
    # The original model is fit with the exact existing fit_one/predict
    # functions. Other fitted models use the same hazard/penalties extended.
    specs=[
        (MODEL_NAMES[2],False,False,False),
        (MODEL_NAMES[3],True,False,False),
        (MODEL_NAMES[4],True,False,True),
        (MODEL_NAMES[5],True,True,False),
        (MODEL_NAMES[6],True,True,True),
    ]
    for name,has_pcs,has_mcs,has_six in specs:
        print('\nFIT:',name,flush=True)
        pred=np.full(len(F['tt']),np.nan)
        theta=None
        history=[]
        for week in range(START_WEEK,END_WEEK+1):
            train=np.flatnonzero(F['tt']<week)
            test=np.flatnonzero(F['tt']==week)
            if not np.any(F['y'][train]):
                raise RuntimeError(f'No training events at week {week}')
            if name==MODEL_NAMES[3]:
                # Exactly the published national model implementation.
                theta=core.fit_one(train,F,X,[],start=theta)
                pred[test]=core.predict(theta,F,X,[],test)
            elif name==MODEL_NAMES[4]:
                # Exactly the original six-ACS/SVI multiplication, with
                # fixed ridge matching the original core.RIDGE of 0.5.
                if float(core.RIDGE)!=RIDGE:
                    raise RuntimeError('core.RIDGE differs from configured 0.5')
                theta=core.fit_one(train,F,X,list(range(6)),start=theta)
                pred[test]=core.predict(theta,F,X,list(range(6)),test)
            else:
                theta=fit_custom(F,X,mob,train,has_pcs,has_mcs,has_six,theta)
                pred[test]=predict_custom(F,X,mob,test,theta,has_pcs,has_mcs,has_six)
            history.append(dict(model=name,week=week,training_events=int(F['y'][train].sum()),
                                **{f'coef_{i}':v for i,v in enumerate(theta)}))
            if week==START_WEEK or (week+1)%10==0 or week==END_WEEK:
                print(f'  week {week:2d}: training events {int(F["y"][train].sum())}',flush=True)
        preds[name]=pred
        pd.DataFrame(history).to_csv(output/f'parameters_{MODEL_NAMES.index(name)+1}.csv',index=False)

    baseline=core.historical_recalibrate(F,preds[MODEL_NAMES[3]])
    audit,_=score(F,baseline,45,91,tie)
    print('\nORIGINAL NATIONAL BASELINE AUDIT:',audit['events'],audit['hit10'],audit['hit25'],
          round(audit['auc'],6),flush=True)
    if (audit['events'],audit['hit10'],audit['hit25']) != (190,99,148) or abs(audit['auc']-.832315)>.002:
        raise RuntimeError('BASELINE AUDIT FAILED. Do not use Figure 2 until original baseline is reproduced.')
    rows=[];weekrows=[]
    for name in MODEL_NAMES:
        p=preds[name]
        # Ranking-only benchmarks are not hazard probabilities.
        # Calibrate genuine hazards using the paper's same past-only rule.
        scales={'rank':p} if name in MODEL_NAMES[:2] else {'raw':p,'cal':core.historical_recalibrate(F,p)}
        for label,prob in scales.items():
            for lo,hi in ((45,91),(8,91)):
                metrics,ws=score(F,prob,lo,hi,tie)
                rows.append(dict(model=name,scale=label,window=f'{lo}-{hi}',**metrics))
                for w,n,e,h10,h25 in ws:
                    weekrows.append(dict(model=name,scale=label,window=f'{lo}-{hi}',
                                         week=w,eligible=n,events=e,hit10=h10,hit25=h25))
    result=pd.DataFrame(rows)
    result.to_csv(output/'figure2_seven_model_results.csv',index=False)
    pd.DataFrame(weekrows).to_csv(output/'figure2_weekly_hits.csv',index=False)
    # Save true one-week-ahead scores for reproducibility.
    import pickle
    with open(output/'predictions.pkl','wb') as f:
        pickle.dump({'county_index':F['ii'],'week':F['tt'],'event':F['y'],'raw':preds},f)
    chosen=result[(result.window=='45-91') & ((result.scale=='cal') | (result.scale=='rank'))].copy()
    chosen['model']=pd.Categorical(chosen.model,categories=MODEL_NAMES,ordered=True)
    chosen=chosen.sort_values('model')
    print('\nFINAL FIGURE 2 TABLE (weeks 45-91):',flush=True)
    print(chosen[['model','events','hit10','capture10','hit25','capture25','auc']].to_string(index=False,float_format=lambda v:f'{v:.3f}'),flush=True)

    # Figure with two capture panels like the manuscript benchmark figure.
    fig,axes=plt.subplots(1,2,figsize=(11.5,6.2),sharey=True)
    yy=np.arange(len(chosen))
    for ax,metric,low,high,title,chance in zip(
        axes,['capture10','capture25'],
        ['capture10_ci_low','capture25_ci_low'],
        ['capture10_ci_high','capture25_ci_high'],
        ['Top 10% capture','Top 25% capture'],[10,25]):
        val=chosen[metric].to_numpy(float)
        lo=chosen[low].to_numpy(float)
        hi=chosen[high].to_numpy(float)
        ax.errorbar(val,yy,xerr=[val-lo,hi-val],fmt='o',color='#235a77',
                    capsize=3,markersize=5)
        ax.axvline(chance,color='grey',linestyle='--',linewidth=1)
        ax.set_xlim(0,100)
        ax.set_xlabel('First reports captured (%)')
        ax.set_title(title)
        ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(yy,MODEL_NAMES)
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.36,right=.98,bottom=.13,top=.90,wspace=.18)
    png=output/'figure2_seven_models.png'
    pdf=output/'figure2_seven_models.pdf'
    fig.savefig(png,dpi=230,facecolor='white')
    fig.savefig(pdf,facecolor='white')
    plt.close(fig)
    print('\nSAVED:',output,flush=True)

if __name__=='__main__':
    main()
