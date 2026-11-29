# -*- coding: utf-8 -*-
"""UNIFIED DG+PCS + [ACS/SVI] + [MCS] + [MMR] + [HCS], 2^4=16 models.
"""
from pathlib import Path
from datetime import datetime
import itertools
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

# ---------------- User options ----------------
PROJECT_ROOT = Path(r'C:\Users\nj7786\Downloads\MeaslesUS')
MODEL_WEEKS = range(8, 92)  # prospective-style weekly coefficient refitting
HOLDOUT_START, HOLDOUT_END = 45, 91
BOOTSTRAP_REPS = 2000
SEED = 20261117
SAVE_PREDICTIONS = True
# ----------------------------------------------

def locate_project():
    opts = [PROJECT_ROOT, Path.cwd()]
    if '__file__' in globals(): opts.insert(0, Path(__file__).resolve().parent.parent)
    for p in opts:
        if (p/'ks_latest'/'c.pkl').is_file() and (p/'code'/'acs_dgpcs_forward_holdout.py').is_file():
            return p
    raise FileNotFoundError('Set PROJECT_ROOT to the MeaslesUS folder containing ks_latest and code.')

ROOT = locate_project()
sys.path.insert(0, str(ROOT/'code'))
import acs_dgpcs_forward_holdout as core
import run_figure2_seven_models as prior
import measles_vaccination_fixed as vaxmod

OUT = ROOT / ('unified_16_models_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
OUT.mkdir(parents=True, exist_ok=False)

# Parameter order: log mu, log DG, log PCS, [log MCS], [log HCS], alpha, betas.
# For all 16 arms, the same study population, training schedule, risk-set rows,
# and structurally tuned gamma, tau, population exponent, rho are used.
def fit_one(F, X, M, H, train, use_mcs, use_hcs, theta0=None):
    n_extra = int(use_mcs)+int(use_hcs)
    nb = X.shape[1]
    log_len = 3+n_extra
    bounds = [(-16.,0.),(-16.,4.),(-16.,4.)]
    if use_mcs: bounds.append((-16.,4.))
    if use_hcs: bounds.append((-16.,4.))
    bounds += [(0.,2.)]+[(-1.5,1.5)]*nb
    default = np.array([-9.,-5.,-5.]+([-5.] if use_mcs else [])+
                       ([-9.] if use_hcs else [])+[.6]+[0.]*nb, dtype=float)
    if theta0 is not None: default = np.asarray(theta0,dtype=float)
    idx = train
    y = F['y'][idx]
    pop = F['P'][idx]
    lnp = F['lnP'][idx]
    dg = F['S'][idx]
    pcs = F['C'][idx]
    mc = M[idx] if use_mcs else None
    hc = H[idx] if use_hcs else None
    xx = X[F['ii'][idx]] if nb else np.empty((len(idx),0))
    def loss_grad(t):
        exp = np.exp(t[:log_len])
        alpha = t[log_len]
        pop_power = np.power(pop,alpha)
        comp0 = pop_power*exp[0]
        comp1 = pop_power*exp[1]*dg
        comp2 = exp[2]*pcs
        comps = [comp0,comp1,comp2]
        k=3
        if use_mcs:
            comps.append(exp[k]*mc);k+=1
        if use_hcs:
            comps.append(exp[k]*hc)
        base = sum(comps)
        factor = np.exp(np.clip(xx@t[log_len+1:],-20.,20.)) if nb else 1.
        lam = np.maximum(base*factor,1.e-12)
        pos = y>0
        penalty = .05*(alpha-1.)**2 + float(prior.RIDGE)*np.dot(t[log_len+1:],t[log_len+1:])
        val = float(lam[~pos].sum() - np.log(-np.expm1(-lam[pos])).sum() + penalty)
        deriv = np.ones(len(lam))
        deriv[pos] = -1./np.expm1(np.minimum(lam[pos],100.))
        grad = np.empty(len(t))
        for j,component in enumerate(comps):
            grad[j] = np.dot(deriv,component*factor)
        grad[log_len] = np.dot(deriv,(comp0+comp1)*lnp*factor)+.1*(alpha-1.)
        if nb: grad[log_len+1:] = xx.T@(deriv*lam)+2*float(prior.RIDGE)*t[log_len+1:]
        return val,grad
    clipped = np.clip(default, [b[0] for b in bounds], [b[1] for b in bounds])
    result = minimize(loss_grad,clipped,method='L-BFGS-B',jac=True,bounds=bounds,
                      options={'maxiter':400,'ftol':1e-10})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError('Nonfinite fit on week '+str(int(F['tt'][train].max())+1))
    if not result.success:
        warnings.warn('Optimizer status: '+str(result.message))
    return result.x,float(result.fun),bool(result.success)


def predict_one(F,X,M,H,test,use_mcs,use_hcs,t):
    j=3; pop=F['P'][test]
    base = np.power(pop,t[3+int(use_mcs)+int(use_hcs)])*(np.exp(t[0])+np.exp(t[1])*F['S'][test]) + np.exp(t[2])*F['C'][test]
    if use_mcs: base=base+np.exp(t[j])*M[test];j+=1
    if use_hcs:
        base = base + np.exp(t[j]) * H[test]
        j += 1  # advance past HCS coefficient before indexing ACS/MMR betas
    nb=X.shape[1]
    if nb:
        beta = t[j+1:]  # j now equals index of population exponent (alpha)
        if len(beta) != nb:
            raise ValueError(f"Predictor coefficient mismatch: X has {nb} columns, beta has {len(beta)} entries")
        base = base * np.exp(np.clip(X[F['ii'][test]] @ beta, -20., 20.))
    return -np.expm1(-np.maximum(base,0.))


def score_predictions(F,p,first,last,tie,with_bootstrap=True):
    # Prior model-comparison scoring matches manuscript's risk rankings and
    # week-block confidence intervals; no new scoring convention introduced.
    scores, weeks = prior.score(F,p,first,last,tie,B=BOOTSTRAP_REPS if with_bootstrap else 0)
    return scores, weeks


def paired_bootstrap(weekly,metrics):
    cal=weekly[weekly.scale=='cal'].copy()
    baseline='DG+PCS'
    base=cal[cal.model==baseline].sort_values('week')
    if len(base)!=47: raise AssertionError('Expected 47 evaluation weeks')
    rng=np.random.default_rng(SEED)
    samples=rng.integers(0,len(base),size=(BOOTSTRAP_REPS,len(base)))
    denom=base.events.to_numpy()[samples].sum(axis=1)
    report=[]
    for name in sorted(cal.model.unique()):
        comp=cal[cal.model==name].sort_values('week')
        if not np.array_equal(base.week.values,comp.week.values) or not np.array_equal(base.events.values,comp.events.values):
            raise ValueError('Mismatched evaluation risk sets: '+name)
        for suffix,metric in [('10','capture10'),('25','capture25')]:
            delta=comp['hit'+suffix].to_numpy()-base['hit'+suffix].to_numpy()
            draws=100.*delta[samples].sum(axis=1)/np.maximum(denom,1.)
            report.append({'model':name,'vs':baseline,'metric':metric,
                           'delta_percentage_points':float(100.*delta.sum()/base.events.sum()),
                           'paired_ci_low':float(np.percentile(draws,2.5)),
                           'paired_ci_high':float(np.percentile(draws,97.5))})
    return pd.DataFrame(report)


def main():
    assert tuple(prior.PAPER_SETTINGS)==(1.5,3.,.5,100.), 'Structural settings mismatch original study'
    c,cw,D,ends = core.load_panel(ROOT,'ks_latest')
    F=core.construct_rows(c,cw,D)
    if (len(c),cw.shape[1],int(F['y'].sum()),int(F['y'][F['tt']>=45].sum()))!=(2153,92,360,190):
        raise RuntimeError('Input panel does not match study: 2153 counties, 92 weeks, 360 events, 190 holdout')
    F['S']=F['S'].astype(np.float32).astype(float)
    F['C']=F['C'].astype(np.float32).astype(float)
    X6, names6 = prior.load_six(ROOT,c)
    M_matrix, m_audit = prior.load_mcs(ROOT,c,cw)
    M = M_matrix[F['ii'],F['tt']].astype(float)
    # Exact development-selected hospital connectivity from your already-run
    # additive hospital sensitivity; never retune hospital parameters on holdout.
    hospital_dir=ROOT/'hospital_additive_sensitivity'
    beds_file=hospital_dir/'hospital_county_coverage.csv'
    selection_file=hospital_dir/'development_hcs_selection.csv'
    if not beds_file.is_file() or not selection_file.is_file():
        raise FileNotFoundError('Run your existing RUN_ADDITIVE_HOSPITAL_CAPACITY.py first; '+
                                'missing '+str(beds_file if not beds_file.is_file() else selection_file))
    beds=pd.read_csv(beds_file,dtype={'fips':str})
    beds['fips']=beds.fips.str.replace(r'\.0$','',regex=True).str.zfill(5)
    if beds.fips.duplicated().any(): raise ValueError('Duplicate hospital FIPS')
    b=c[['fips']].merge(beds[['fips','listed_beds']],on='fips',how='left',validate='one_to_one').listed_beds.to_numpy(float)
    if not np.isfinite(b).all() or (b<0).any(): raise ValueError('Missing or invalid hospital county bed values')
    sel=pd.read_csv(selection_file)
    sel=sel.loc[sel.training_NLL.idxmin()]
    attr=np.power(b+1.,float(sel.a))
    A=attr[:,None]*np.exp(-np.asarray(D,dtype=float)/float(sel.rho_km))
    np.fill_diagonal(A,0.)
    A/= (A.sum(axis=0)+attr)[None,:]
    R=np.zeros(cw.shape,dtype=float)
    for delay in range(1,9): R[:,delay:]+=cw[:,:-delay]*np.exp(-(delay-1)/3.)
    Hmatrix=(A@R).astype(np.float32)
    H=Hmatrix[F['ii'],F['tt']].astype(float)
    del A,Hmatrix,R
    # Pre-2025 vaccination file, using the original manuscript's missingness
    # handling. Never substitute more recent vaccine data silently.
    vpath=ROOT/'vaxrates_counties.csv'
    if not vpath.is_file(): raise FileNotFoundError('Missing '+str(vpath))
    vraw,va=vaxmod.load_vaccination(vpath,'2018-2019')
    zv,merged,vinfo=vaxmod.standardize_vaccination(vraw,c)
    if np.asarray(X6).shape!=(len(c),6): raise ValueError('Unexpected ACS/SVI 6-column feature shape')
    XX=np.asarray(X6,dtype=float)
    if not np.isfinite(XX).all() or not np.isfinite(zv).all() or not np.isfinite(M).all() or not np.isfinite(H).all():
        raise ValueError('A predictor contains NaN/Inf')
    audit=pd.DataFrame([{'counties':len(c),'weeks':cw.shape[1],
       'total_first_reports':int(F['y'].sum()),'holdout_first_reports':int(F['y'][F['tt']>=45].sum()),
       'hospital_a':float(sel.a),'hospital_rho_km':float(sel.rho_km),
       'hospital_total_beds':float(b.sum()),'vax_missing_pct':vinfo['missing_rate_percent'],
       'calibration':'historical preceding predictions',
       'hcs_specification':'additive to PCS, not replacing PCS',
       'structural_selection':'development weeks 0-44',
       'fit_schedule':'weekly past-only through weeks 8-91'}])
    audit.to_csv(OUT/'input_and_model_audit.csv',index=False)
    merged.to_csv(OUT/'vaccination_covariate_audit.csv',index=False)
    pred_dir=OUT/'holdout_predictions'; pred_dir.mkdir(exist_ok=True)
    tie=np.random.default_rng(1).random(len(F['tt']))
    metrics=[];weekly=[];coeff=[];probabilities={}
    opts=list(itertools.product((False,True),repeat=4))
    # Baseline first, followed by increasing number of added feature groups.
    opts.sort(key=lambda x:(sum(x),x))
    for ia,(acs,mcs,mmr,hcs) in enumerate(opts,1):
        parts=['DG+PCS']+(["ACS/SVI"] if acs else [])+(["MCS"] if mcs else [])+(["MMR"] if mmr else [])+(["HCS"] if hcs else [])
        model=' + '.join(parts)
        print(f'\n[{ia}/16] {model}',flush=True)
        X=np.column_stack(([XX] if acs else [])+([zv[:,None]] if mmr else [])) if (acs or mmr) else np.empty((len(c),0))
        raw=np.full(len(F['tt']),np.nan)
        theta=None
        for week in MODEL_WEEKS:
            train=np.flatnonzero(F['tt']<week)
            test=np.flatnonzero(F['tt']==week)
            theta,nll,success=fit_one(F,X,M,H,train,mcs,hcs,theta)
            raw[test]=predict_one(F,X,M,H,test,mcs,hcs,theta)
            coeff.append({'model':model,'week':week,'training_events':int(F['y'][train].sum()),
                          'training_nll_penalized':nll,'converged':success,
                          **{f'theta_{j}':float(x) for j,x in enumerate(theta)}})
            if week in (8,20,32,44,56,68,80,91): print('  fitted week',week,flush=True)
        if not np.isfinite(raw[F['tt']>=8]).all():raise RuntimeError('Missing forecast probability: '+model)
        calibrated=core.historical_recalibrate(F,raw)
        for scale,p in (('raw',raw),('cal',calibrated)):
            s,ws=score_predictions(F,p,HOLDOUT_START,HOLDOUT_END,tie)
            metrics.append({'model':model,'ACS_SVI':acs,'mobility':mcs,'vaccination':mmr,
                            'hospital_capacity':hcs,'scale':scale,'window':'45-91',**s})
            for w,n,e,h10,h25 in ws:
                weekly.append({'model':model,'scale':scale,'week':int(w),
                               'eligible':int(n),'events':int(e),'hit10':int(h10),'hit25':int(h25)})
        if SAVE_PREDICTIONS:
            ids=np.flatnonzero((F['tt']>=45)&(F['tt']<=91))
            pd.DataFrame({'fips':c.fips.iloc[F['ii'][ids]].to_numpy(),
                'week':F['tt'][ids],'first_report':F['y'][ids].astype(int),
                'raw':raw[ids],'cal':calibrated[ids]}).to_csv(
                pred_dir/(f'model_{ia:02d}.csv.gz'),index=False,compression='gzip')
        pd.DataFrame(metrics).to_csv(OUT/'sixteen_model_holdout_metrics.csv',index=False)
        pd.DataFrame(weekly).to_csv(OUT/'sixteen_model_weekly_hits.csv',index=False)
        pd.DataFrame(coeff).to_csv(OUT/'sixteen_model_weekly_coefficients.csv',index=False)
    met=pd.DataFrame(metrics)
    week=pd.DataFrame(weekly)
    if len(met)!=32 or len(week)!=16*2*47: raise RuntimeError('16-arm output incomplete')
    baseline=met[(met.model=='DG+PCS')&(met.scale=='cal')].iloc[0]
    print('\nBASELINE CHECK: expect 190 events / 99 top10 / 148 top25')
    passed=(int(baseline.events),int(baseline.hit10),int(baseline.hit25))==(190,99,148)
    print('Baseline reproduced:',passed)
    if not passed:
        print('WARNING: baseline differs from paper; investigate before citing this analysis.')
    paired=paired_bootstrap(week,met)
    paired.to_csv(OUT/'sixteen_model_paired_capture_differences.csv',index=False)
    table=met[met.scale=='cal'].sort_values(['capture25','capture10','auc'],ascending=False)
    table.to_csv(OUT/'sixteen_model_calibrated_summary.csv',index=False)
    print('\nCALIBRATED COMPARISON\n',table[['model','events','hit10','capture10','hit25','capture25','auc']].to_string(index=False))
    print('\nFILES:',OUT)
    print('HOSPITAL HCS is ADDED to baseline PCS; existing separate replacement check is not overwritten.')

if __name__=='__main__':
    main()
