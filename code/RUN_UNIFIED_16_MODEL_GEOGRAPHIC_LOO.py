# -*- coding: utf-8 -*-
"""16-specification geographic leave-one-region-out analysis, weeks 45--91.
"""
from pathlib import Path
from datetime import datetime
import sys, itertools, math, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(r'C:\Users\nj7786\Downloads\MeaslesUS')
BOOTSTRAP_REPS = 2000
SEED = 20261117
FORECAST_WEEKS = range(8, 92)
HOLDOUT_WEEKS = range(45, 92)
REGIONS = {
    'TX/NM/KS': ('TX','NM','KS'),
    'West': ('AZ','CA','CO','ID','MT','NV','WA','WY'),
    'South': ('AR','DE','FL','GA','KY','MS','NC','SC','WV'),
    'Midwest': ('IN','MI','MO','ND','OH','SD','WI'),
    'Northeast': ('CT','ME','NH','NY','PA','RI'),
}

def locate_project():
    choices=[PROJECT_ROOT,Path.cwd()]
    if '__file__' in globals(): choices.insert(0,Path(__file__).resolve().parent.parent)
    for p in choices:
        if (p/'ks_latest'/'c.pkl').is_file() and (p/'code'/'run_figure2_seven_models.py').is_file():
            return p
    raise FileNotFoundError('Set PROJECT_ROOT to the MeaslesUS directory.')

ROOT=locate_project()
sys.path.insert(0,str(ROOT/'code'))
import acs_dgpcs_forward_holdout as core
import run_figure2_seven_models as prior
import measles_vaccination_fixed as vaxmod
import region_leave_one_out_full as geographical

OUT=ROOT/('unified_16_geographic_LOO_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
OUT.mkdir(parents=True,exist_ok=False)

def log(*args):
    print(*args,flush=True)

# Model fit and predict math copied exactly from the corrected national
# 16-specification comparison, including the repaired HCS coefficient index.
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


def load_hospital(c,cw,D):
    folder=ROOT/'hospital_additive_sensitivity'
    beds_file=folder/'hospital_county_coverage.csv'
    chosen_file=folder/'development_hcs_selection.csv'
    if not beds_file.is_file() or not chosen_file.is_file():
        raise FileNotFoundError('Missing hospital inputs in '+str(folder))
    bed=pd.read_csv(beds_file,dtype={'fips':str})
    bed['fips']=bed.fips.str.replace(r'\.0$','',regex=True).str.zfill(5)
    if bed.fips.duplicated().any(): raise ValueError('Duplicate hospital county FIPS')
    merged=c[['fips']].merge(bed[['fips','listed_beds']],on='fips',how='left',validate='one_to_one')
    b=merged.listed_beds.to_numpy(float)
    if not np.isfinite(b).all() or (b<0).any():
        raise ValueError('Missing/invalid hospital beds after FIPS match')
    chosen=pd.read_csv(chosen_file)
    sel=chosen.loc[chosen.training_NLL.idxmin()]
    a,rho=float(sel.a),float(sel.rho_km)
    attr=(b+1.)**a
    A=attr[:,None]*np.exp(-np.asarray(D,float)/rho)
    np.fill_diagonal(A,0.)
    A/= (A.sum(axis=0)+attr)[None,:]
    log('HCS development selection:',a,rho,'km; total listed beds',int(b.sum()))
    return A,dict(hospital_a=a,hospital_rho_km=rho,listed_beds=int(b.sum()))

def hcs_for_tau(A,cw,F,tau):
    recent=np.zeros(cw.shape,float)
    for delay in range(1,9):
        recent[:,delay:]+=cw[:,:-delay]*np.exp(-(delay-1.)/tau)
    matrix=(A@recent).astype(np.float32)
    return matrix[F['ii'],F['tt']].astype(float)

def regional_weekly(F,p,target,region,geo,tie):
    table=[]
    for w in HOLDOUT_WEEKS:
        ids=np.flatnonzero((F['tt']==w)&target[F['ii']])
        if not len(ids) or not np.isfinite(p[ids]).all():
            raise ValueError(f'{region} {geo} missing predictions at week {w}')
        order=ids[np.lexsort((tie[ids],-p[ids]))]
        y=F['y'][order]
        n=len(order)
        table.append(dict(region=region,geography=geo,week=w,eligible=n,
                          events=int(y.sum()),
                          hit10=int(y[:max(1,math.ceil(.1*n))].sum()),
                          hit25=int(y[:max(1,math.ceil(.25*n))].sum())))
    return table

def get_metrics(F,p,target,weekly):
    use=np.flatnonzero((F['tt']>=45)&(F['tt']<=91)&target[F['ii']])
    events=sum(x['events'] for x in weekly)
    if not len(use) or not 0<events<len(use):raise ValueError('No positive or negative outcomes')
    h10=sum(x['hit10'] for x in weekly);h25=sum(x['hit25'] for x in weekly)
    return dict(events=events,county_weeks=len(use),hit10=h10,hit25=h25,
                capture10=100*h10/events,capture25=100*h25/events,
                auc=roc_auc_score(F['y'][use],p[use]))

def fit_geography(F,X,M,H,allowed,targets,region,geography,model,use_mcs,use_hcs):
    p=np.full(len(F['tt']),np.nan)
    coefficients=[]
    theta=None
    for w in FORECAST_WEEKS:
        train=np.flatnonzero((F['tt']<w)&allowed[F['ii']])
        test=np.flatnonzero((F['tt']==w)&targets[F['ii']])
        if not len(test):continue
        if len(train)==0 or not np.any(F['y'][train]):
            raise ValueError(f'No training events in {region}/{geography}, week {w}')
        if np.any(~allowed[F['ii'][train]]) or (F['tt'][train]>=w).any():
            raise AssertionError('Held-out outcomes or future weeks used in fit')
        theta,nll,success=fit_one(F,X,M,H,train,use_mcs,use_hcs,theta)
        p[test]=predict_one(F,X,M,H,test,use_mcs,use_hcs,theta)
        coefficients.append({'region':region,'geography':geography,'model':model,
            'week':w,'training_rows':len(train),'training_events':int(F['y'][train].sum()),
            'nll':nll,'converged':success,
            **{f'theta_{k}':float(v) for k,v in enumerate(theta)}})
        if w in (8,20,32,44,56,68,80,91):
            log('   week',w,'fitted; training reports:',int(F['y'][train].sum()))
    return p,coefficients

def paired_summary(weekly):
    df=pd.DataFrame(weekly)
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,47,size=(BOOTSTRAP_REPS,47))
    results=[]
    for geo in ('included','held_out'):
        base=df[(df.model=='DG+PCS')&(df.geography==geo)].groupby('week',as_index=False)[['events','hit10','hit25']].sum().sort_values('week')
        assert len(base)==47
        den=base.events.to_numpy()[draws].sum(axis=1)
        for model in sorted(df.model.unique()):
            comp=df[(df.model==model)&(df.geography==geo)].groupby('week',as_index=False)[['events','hit10','hit25']].sum().sort_values('week')
            if not np.array_equal(comp.week,base.week) or not np.array_equal(comp.events,base.events):
                raise ValueError('Mismatched model benchmark weeks')
            for k in (10,25):
                diff=comp['hit'+str(k)].to_numpy()-base['hit'+str(k)].to_numpy()
                vals=100*diff[draws].sum(axis=1)/np.maximum(den,1)
                results.append(dict(geography=geo,model=model,reference='DG+PCS',metric='top'+str(k),
                  delta_hits=int(diff.sum()),delta_pp=100*diff.sum()/base.events.sum(),
                  ci_low_pp=np.percentile(vals,2.5),ci_high_pp=np.percentile(vals,97.5)))
    return pd.DataFrame(results)

def main():
    assert tuple(prior.PAPER_SETTINGS)==(1.5,3.,.5,100.)
    c,cw,D,ends=core.load_panel(ROOT,'ks_latest')
    F=core.construct_rows(c,cw,D)
    F['S']=F['S'].astype(np.float32).astype(float)
    F['C']=F['C'].astype(np.float32).astype(float)
    if (len(c),cw.shape[1],int(F['y'].sum()),int(F['y'][F['tt']>=45].sum()))!=(2153,92,360,190):
        raise ValueError('Input panel does not match 2153/92/360/190 reference')
    X6,names6=prior.load_six(ROOT,c)
    X6=np.asarray(X6,float)
    Mmatrix,m_audit=prior.load_mcs(ROOT,c,cw)
    M=np.asarray(Mmatrix[F['ii'],F['tt']],float)
    A,haudit=load_hospital(c,cw,D)
    vraw,va=vaxmod.load_vaccination(ROOT/'vaxrates_counties.csv','2018-2019')
    zv,merged,vinfo=vaxmod.standardize_vaccination(vraw,c)
    zv=np.asarray(zv,float)
    if X6.shape!=(len(c),6) or not all(np.isfinite(a).all() for a in (X6,M,zv)):
        raise ValueError('Invalid or missing ACS/SVI, mobility, or vaccine data')
    log('Preparing original 36-configuration development-only structural search')
    bank=geographical.ExposureBank(c,cw,D)
    region_struct={}
    all_county=np.ones(len(c),bool)
    region_targets={r:c.state.isin(states).to_numpy() for r,states in REGIONS.items()}
    for region,target in region_targets.items():
        if not target.any():raise ValueError('Missing region '+region)
        other=~target
        selected,details=geographical.tune_outside(core,F,bank,other,region,OUT)
        region_struct[region]=selected
        log('STRUCTURE:',region,selected)
    pd.DataFrame([dict(region=r,gamma=s[0],tau=s[1],a=s[2],rho_km=s[3])
                  for r,s in region_struct.items()]).to_csv(OUT/'selected_geographic_structures.csv',index=False)
    all_metrics=[];all_weekly=[];all_coeff=[]
    tie=np.random.default_rng(1).random(len(F['tt']))
    combos=sorted(itertools.product((False,True),repeat=4),key=lambda x:(sum(x),x))
    # The included model must use national training for every region. Refit
    # once per model; its region-specific rankings come from same probabilities.
    for i,(acs,mcs,mmr,hcs) in enumerate(combos,1):
        model='DG+PCS'+(' + ACS/SVI' if acs else '')+(' + MCS' if mcs else '')+(' + MMR' if mmr else '')+(' + HCS' if hcs else '')
        log(f'\n[{i}/16] {model}')
        pieces=([X6] if acs else [])+([zv[:,None]] if mmr else [])
        X=np.column_stack(pieces) if pieces else np.zeros((len(c),0),float)
        Hnational=hcs_for_tau(A,cw,F,prior.PAPER_SETTINGS[1]) if hcs else np.zeros(len(F['tt']))
        fullp,coef=fit_geography(F,X,M,Hnational,all_county,all_county,'ALL','included',model,mcs,hcs)
        all_coeff.extend(coef)
        for region,target in region_targets.items():
            ws=regional_weekly(F,fullp,target,region,'included',tie)
            metric=get_metrics(F,fullp,target,ws)
            all_metrics.append(dict(region=region,geography='included',model=model,window='45-91',**metric))
            all_weekly.extend([dict(x,model=model) for x in ws])
        for region,target in region_targets.items():
            settings=region_struct[region]
            Fr=bank.attach(F,settings) if tuple(settings)!=tuple(prior.PAPER_SETTINGS) else F
            Hregional=hcs_for_tau(A,cw,Fr,settings[1]) if hcs else np.zeros(len(F['tt']))
            log('   HELD OUT',region)
            pred,coef=fit_geography(Fr,X,M,Hregional,~target,target,region,'held_out',model,mcs,hcs)
            all_coeff.extend(coef)
            ws=regional_weekly(Fr,pred,target,region,'held_out',tie)
            metric=get_metrics(Fr,pred,target,ws)
            all_metrics.append(dict(region=region,geography='held_out',model=model,window='45-91',**metric))
            all_weekly.extend([dict(x,model=model) for x in ws])
        pd.DataFrame(all_metrics).to_csv(OUT/'sixteen_geographic_regional_metrics.csv',index=False)
        pd.DataFrame(all_weekly).to_csv(OUT/'sixteen_geographic_weekly_hits.csv',index=False)
        pd.DataFrame(all_coeff).to_csv(OUT/'sixteen_geographic_weekly_coefficients.csv',index=False)
        log('  Saved checkpoint:',i,'of 16 models')
    regional=pd.DataFrame(all_metrics)
    if len(regional)!=16*2*5:raise RuntimeError('Incomplete geographic comparison')
    aggregate=[]
    for (model,geo),g in regional.groupby(['model','geography']):
        if len(g)!=5 or g.events.sum()!=190:
            raise ValueError('Geographic outcomes mismatch: '+model+' '+geo)
        aggregate.append(dict(model=model,geography=geo,events=190,
           hit10=int(g.hit10.sum()),hit25=int(g.hit25.sum()),
           capture10=100*g.hit10.sum()/190,capture25=100*g.hit25.sum()/190,
           note='Regional AUCs in sixteen_geographic_regional_metrics.csv'))
    summary=pd.DataFrame(aggregate).sort_values(['geography','capture25','capture10'],ascending=[True,False,False])
    summary.to_csv(OUT/'sixteen_geographic_aggregate_45_91.csv',index=False)
    paired=paired_summary(all_weekly)
    paired.to_csv(OUT/'sixteen_geographic_paired_95CI.csv',index=False)
    print('\nFULL 16-MODEL GEOGRAPHIC HOLDOUT SUMMARY\n',summary.to_string(index=False),flush=True)
    print('\nPAIRED DIFFERENCES: HELD OUT MODEL MINUS HELD OUT DG+PCS\n',
          paired[paired.geography=='held_out'].to_string(index=False),flush=True)
    b=summary[(summary.model=='DG+PCS')&(summary.geography=='held_out')].iloc[0]
    expected=(190,66,108)
    actual=(int(b.events),int(b.hit10),int(b.hit25))
    print('\nBaseline held-out audit:',actual,'; original eight-model reference:',expected)
    if actual!=expected:
        print('WARNING: This full refit does NOT reproduce the prior eight-model',
              'geographic baseline. Check model-specific structural tuning /',
              'covariate fitting before treating it as a direct continuation',
              'of the original eight-model table.',flush=True)
    else:
        print('BASELINE geographic 190/66/108 REPRODUCED',flush=True)
    print('SAVED:',OUT,flush=True)

if __name__=='__main__':
    main()
