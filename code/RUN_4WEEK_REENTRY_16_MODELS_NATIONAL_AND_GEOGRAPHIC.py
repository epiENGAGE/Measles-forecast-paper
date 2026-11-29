# -*- coding: utf-8 -*-
"""FOUR-WEEK CASE-FREE REENTRY: 16 national + geographic held-out models.
"""
from pathlib import Path
from datetime import datetime
import sys, itertools, math, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(r'C:\Users\nj7786\Downloads\MeaslesUS')
CASE_FREE_WEEKS = 4
BOOTSTRAP_REPS = 2000             # geographic paired differences
NATIONAL_BOOTSTRAP_REPS = 20000  # national capture and paired differences
SEED = 20261117
FORECAST_WEEKS = range(8, 92)
HOLDOUT_WEEKS = range(45, 92)
SAVE_COUNTY_PREDICTIONS = True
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

OUT=ROOT/('four_week_reentry_16_national_geographic_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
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



def construct_reentry_rows(core,c,cw,D):
    """Construct the ALL-county-week scaffold; retain actual cases for exposure."""
    counts=np.asarray(cw,dtype=float)
    if counts.ndim!=2 or counts.shape!=(len(c),92):
        raise ValueError('Unexpected case array dimensions')
    if not np.isfinite(counts).all() or (counts<0).any():
        raise ValueError('Case counts contain negative or nonfinite values')
    # Using zero cases here only constructs the full risk-set scaffold. Actual
    # case history is supplied to ExposureBank separately; never use the
    # zero-case scaffold S/C as exposure features.
    scaffold=core.construct_rows(c,np.zeros_like(cw),D)
    ii=np.asarray(scaffold['ii'],dtype=int)
    tt=np.asarray(scaffold['tt'],dtype=int)
    if ii.min()<0 or ii.max()>=len(c) or tt.min()<0 or tt.max()>=92:
        raise ValueError('Unexpected scaffold county/week indices')
    prior4=np.zeros(counts.shape,dtype=bool)
    for lag in range(1,CASE_FREE_WEEKS+1):
        prior4[:,lag:] |= (counts[:,:-lag] > 0)
    eligible=~prior4
    event=(counts>0)&eligible
    use=eligible[ii,tt]
    F={key:np.asarray(value)[use].copy() for key,value in scaffold.items()
       if isinstance(value,np.ndarray) and len(value)==len(ii)}
    # Keep non-row metadata if any, so bank.attach remains compatible.
    for key,value in scaffold.items():
        if key not in F: F[key]=value
    F['y']=event[ii[use],tt[use]].astype(float)
    if len(np.unique(F['ii']*92+F['tt'])) != len(F['tt']):
        raise ValueError('Duplicate county-week rows')
    if not all(np.count_nonzero(tt==w)==len(c) for w in FORECAST_WEEKS):
        raise RuntimeError('Zero-case scaffold failed to include every county for every forecast week')
    if (F['y']>0).sum()!=int(event[eligible].sum()):
        raise RuntimeError('Reentry event encoding mismatch')
    event_rows=[]
    for week in HOLDOUT_WEEKS:
        event_rows.append(dict(week=week,eligible=int(eligible[:,week].sum()),
             reentry_events=int(event[:,week].sum()),
             original_first_reports=None))
    return F,eligible,event,pd.DataFrame(event_rows)


def load_paper_geographic_structures(root,core,origF,bank):
    # Prefer the exact structures from the already completed unified analysis.
    folders=sorted(root.glob('unified_16_geographic_LOO_*/selected_geographic_structures.csv'),
                   key=lambda x:x.stat().st_mtime, reverse=True)
    for path in folders:
        d=pd.read_csv(path)
        if not {'region','gamma','tau','a','rho_km'}.issubset(d.columns): continue
        if set(d.region)==set(REGIONS) and d.region.is_unique:
            ss={r:tuple(float(row[k]) for k in ('gamma','tau','a','rho_km'))
                for r,row in d.set_index('region').iterrows()}
            log('Original geographic structures loaded from:',path)
            return ss,str(path)
    log('No saved original structural choices; running original-first-report',
        'development-only structural selection on weeks 0--44.')
    choices={}
    for name,states in REGIONS.items():
        # original first-report outcomes, never reentry outcomes or holdout
        target=orig_c.state.isin(states).to_numpy()
        s,details=geographical.tune_outside(core,origF,bank,~target,name,OUT)
        choices[name]=tuple(float(v) for v in s)
    return choices,'development-only 36-setting original-first-report search'


def pooled_metrics(F,p,selected,weekly):
    ids=np.flatnonzero((F['tt']>=45)&(F['tt']<=91)&selected[F['ii']])
    events=int(sum(w['events'] for w in weekly))
    h10=int(sum(w['hit10'] for w in weekly))
    h25=int(sum(w['hit25'] for w in weekly))
    if len(ids)==0 or not 0<events<len(ids):
        raise ValueError('Pooled AUC undefined due to empty/one-class evaluation')
    if not np.isfinite(p[ids]).all(): raise ValueError('Nonfinite prediction scores')
    return dict(county_weeks=len(ids),events=events,hit10=h10,hit25=h25,
                capture10=100*h10/events,capture25=100*h25/events,
                auc=float(roc_auc_score(F['y'][ids],p[ids])))


def national_weekly(F,p,ties):
    rows=[]
    for w in HOLDOUT_WEEKS:
        ids=np.flatnonzero(F['tt']==w)
        if not len(ids):raise ValueError('Empty national forecast week')
        order=ids[np.lexsort((ties[ids],-p[ids]))]
        y=F['y'][order]
        n=len(order)
        rows.append(dict(week=w,eligible=n,events=int(y.sum()),
          hit10=int(y[:max(1,math.ceil(.1*n))].sum()),
          hit25=int(y[:max(1,math.ceil(.25*n))].sum())))
    return rows


def capture_bootstrap(weekly,nreps,seed):
    d=pd.DataFrame(weekly).sort_values('week')
    rng=np.random.default_rng(seed)
    draw=rng.integers(0,len(d),size=(nreps,len(d)))
    den=d.events.to_numpy()[draw].sum(1)
    valid=den>0
    if not valid.any():raise ValueError('No nonzero-event bootstrap draws')
    result={}
    for k in (10,25):
        values=100*d['hit'+str(k)].to_numpy()[draw][valid].sum(1)/den[valid]
        low,high=np.percentile(values,[2.5,97.5])
        result[f'capture{k}_ci_low']=float(low)
        result[f'capture{k}_ci_high']=float(high)
    return result


def paired_national(weekly):
    d=pd.DataFrame(weekly)
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,47,size=(NATIONAL_BOOTSTRAP_REPS,47))
    out=[]
    for scale in ('raw','cal'):
        b=d[(d.model=='DG+PCS')&(d.scale==scale)].sort_values('week')
        if len(b)!=47:raise RuntimeError('Missing baseline national weeks')
        denom=b.events.to_numpy()[draws].sum(1)
        for name in sorted(d.model.unique()):
            q=d[(d.model==name)&(d.scale==scale)].sort_values('week')
            if not np.array_equal(q.week,b.week) or not np.array_equal(q.events,b.events):
                raise ValueError('National unmatched weekly outcomes '+name)
            for k in (10,25):
                diff=q['hit'+str(k)].to_numpy()-b['hit'+str(k)].to_numpy()
                values=100*diff[draws].sum(1)/np.maximum(denom,1)
                low,high=np.percentile(values,[2.5,97.5])
                out.append(dict(scale=scale,model=name,reference='DG+PCS',
                                threshold=k,delta_hits=int(diff.sum()),
                                delta_pp=float(100*diff.sum()/b.events.sum()),
                                ci_low_pp=float(low),ci_high_pp=float(high)))
    return pd.DataFrame(out)


def save_county_scores(F,p,c,model_num,region,arm):
    if not SAVE_COUNTY_PREDICTIONS:return
    ids=np.flatnonzero((F['tt']>=45)&(F['tt']<=91))
    name=f'model_{model_num:02d}_{arm}_{region.replace("/","-").replace(" ","_")}.csv.gz'
    pd.DataFrame(dict(fips=c.fips.iloc[F['ii'][ids]].to_numpy(),
        week=F['tt'][ids],reentry_event=F['y'][ids].astype(int),probability=p[ids]
    )).to_csv(OUT/'predictions'/name,index=False,compression='gzip')


def main():
    global orig_c
    assert tuple(prior.PAPER_SETTINGS)==(1.5,3.,.5,100.)
    c,cw,D,ends=core.load_panel(ROOT,'ks_latest')
    orig_c=c
    original=core.construct_rows(c,cw,D)
    original_counts=(int(original['y'].sum()),
                     int(original['y'][original['tt']>=45].sum()))
    if (len(c),cw.shape[1],*original_counts)!=(2153,92,360,190):
        raise ValueError(f'Original panel not recognized: {len(c)}, {cw.shape[1]}, {original_counts}')
    # F contains all and only dynamically eligible county weeks with new labels
    F0,eligible,event,weekly_audit=construct_reentry_rows(core,c,cw,D)
    weekly_audit['original_first_reports']=[int(original['y'][original['tt']==w].sum())
                                             for w in HOLDOUT_WEEKS]
    weekly_audit.to_csv(OUT/'reentry_weekly_eligibility_audit.csv',index=False)
    n_early=int(F0['y'][F0['tt']<45].sum())
    n_late=int(F0['y'][(F0['tt']>=45)&(F0['tt']<=91)].sum())
    original_eligible_weekly={w:int(np.count_nonzero(original['tt']==w)) for w in HOLDOUT_WEEKS}
    count_ineligible_with_cases=int(((np.asarray(cw)>0)&~eligible)[:,45:92].sum())
    log('ORIGINAL first reports: development',original_counts[0]-original_counts[1],
        'postdevelopment',original_counts[1]);
    log('REENTRY 4-week-quiet events: development',n_early,
        'postdevelopment',n_late,'; heldout county-weeks',
        int(((F0['tt']>=45)&(F0['tt']<=91)).sum()))
    if n_late < 190:
        raise RuntimeError('Reentry must contain all first reports; got fewer than 190. Check event construction.')
    if n_late<=0:raise ValueError('No reentry target events')
    log('A case during exclusion resets the clock; ineligible case-weeks in holdout:',
        count_ineligible_with_cases)
    X6,names6=prior.load_six(ROOT,c)
    X6=np.asarray(X6,float)
    Mmatrix,m_audit=prior.load_mcs(ROOT,c,cw)
    M=np.asarray(Mmatrix[F0['ii'],F0['tt']],float)
    A,haudit=load_hospital(c,cw,D)
    vraw,va=vaxmod.load_vaccination(ROOT/'vaxrates_counties.csv','2018-2019')
    zv,merged,vinfo=vaxmod.standardize_vaccination(vraw,c)
    zv=np.asarray(zv,float)
    if X6.shape!=(len(c),6) or not all(np.isfinite(x).all() for x in (X6,M,zv)):
        raise ValueError('Invalid ACS/SVI, MCS, or vaccination inputs')
    bank=geographical.ExposureBank(c,cw,D)
    # Crucial: use the REAL case-history exposure bank, not zero-case S/C.
    Fnational=bank.attach(F0,tuple(prior.PAPER_SETTINGS))
    if len(Fnational['tt'])!=len(F0['tt']) or not np.array_equal(Fnational['y'],F0['y']):
        raise RuntimeError('ExposureBank did not preserve reentry rows/labels')
    for k in ('S','C'):
        if not np.isfinite(Fnational[k]).all():raise ValueError('Nonfinite '+k+' exposure')
    # Validate exposures on original eligible rows against original construct_rows
    sample=bank.attach(original,tuple(prior.PAPER_SETTINGS))
    for k in ('S','C'):
        md=float(np.max(np.abs(np.asarray(sample[k])-np.asarray(original[k]))))
        log('Original risk-set exposure bank check',k,'max abs diff',md)
        if md>1e-3*max(1.,float(np.max(np.abs(original[k])))):
            raise RuntimeError('ExposureBank '+k+' disagrees with original panel; stop to audit.')
    original=None;sample=None
    structs,structure_source=load_paper_geographic_structures(ROOT,core,core.construct_rows(c,cw,D),bank)
    pd.DataFrame([dict(region=r,gamma=s[0],tau=s[1],a=s[2],rho_km=s[3])
                  for r,s in structs.items()]).to_csv(OUT/'original_geographic_structures.csv',index=False)
    targets={r:c.state.isin(states).to_numpy() for r,states in REGIONS.items()}
    Fregional={r:bank.attach(F0,ss) for r,ss in structs.items()}
    if any(len(fr['tt'])!=len(F0['tt']) for fr in Fregional.values()):
        raise RuntimeError('Geographic exposure bank changed row counts')
    all_c=np.ones(len(c),bool)
    tie=np.random.default_rng(1).random(len(F0['tt']))
    meta=dict(rule='eligible if prior 4 completed reporting weeks have zero cases',
        target='report in next week among eligible counties; recurrent events permitted',
        selection='original paper structure selections from weeks 0-44; not retuned',
        structure_source=structure_source, forecast_weeks='8-91',test_weeks='45-91',
        regional_ranking='within region',national_ranking='all eligible counties',
        national_calibration='historical past-only method from core',
        geographic_scale='raw',first_report_holdout=190,reentry_holdout=n_late,
        original_region_fitting='held-out outcomes omitted from training',
        hospital_mode='additive hospital Huff exposure alongside PCS',
        geographic_bootstrap_reps=BOOTSTRAP_REPS,
        national_bootstrap_reps=NATIONAL_BOOTSTRAP_REPS)
    pd.DataFrame([meta]).to_csv(OUT/'methods_and_input_audit.csv',index=False)
    (OUT/'predictions').mkdir(exist_ok=True)
    national_scores=[];national_weeks=[];geo_scores=[];geo_weeks=[];all_coeff=[]
    combos=sorted(itertools.product((False,True),repeat=4),key=lambda x:(sum(x),x))
    Hnational_by_tau={}
    for no,(acs,mcs,mmr,hcs) in enumerate(combos,1):
        model='DG+PCS'+(' + ACS/SVI' if acs else '')+(' + MCS' if mcs else '')+(' + MMR' if mmr else '')+(' + HCS' if hcs else '')
        log(f'\n[{no}/16] {model}')
        pieces=([X6] if acs else [])+([zv[:,None]] if mmr else [])
        X=np.column_stack(pieces) if pieces else np.zeros((len(c),0),float)
        if hcs and 'national' not in Hnational_by_tau:
            Hnational_by_tau['national']=hcs_for_tau(A,cw,Fnational,prior.PAPER_SETTINGS[1])
        H=Hnational_by_tau['national'] if hcs else np.zeros(len(F0['tt']))
        raw,coef=fit_geography(Fnational,X,M,H,all_c,all_c,'ALL','national',model,mcs,hcs)
        all_coeff.extend(coef)
        calibrated=core.historical_recalibrate(Fnational,raw)
        for scale,p in (('raw',raw),('cal',calibrated)):
            week=national_weekly(Fnational,p,tie)
            metric=pooled_metrics(Fnational,p,all_c,week)
            metric.update(capture_bootstrap(week,NATIONAL_BOOTSTRAP_REPS,SEED))
            national_scores.append(dict(model=model,scale=scale,window='45-91',**metric))
            national_weeks.extend([dict(x,model=model,scale=scale) for x in week])
        save_county_scores(Fnational,calibrated,c,no,'ALL','national_cal')
        log(' NATIONAL calibrated:',national_scores[-1]['events'],'events; hits',
            national_scores[-1]['hit10'],national_scores[-1]['hit25'])
        for region,target in targets.items():
            ws=regional_weekly(Fnational,raw,target,region,'included',tie)
            metr=pooled_metrics(Fnational,raw,target,ws)
            geo_scores.append(dict(region=region,geography='included',model=model,window='45-91',**metr))
            geo_weeks.extend([dict(x,model=model) for x in ws])
        for region,target in targets.items():
            Fr=Fregional[region]
            if hcs and region not in Hnational_by_tau:
                Hnational_by_tau[region]=hcs_for_tau(A,cw,Fr,structs[region][1])
            Hr=Hnational_by_tau[region] if hcs else np.zeros(len(Fr['tt']))
            log(' HELD OUT',region)
            pred,coef=fit_geography(Fr,X,M,Hr,~target,target,region,'held_out',model,mcs,hcs)
            all_coeff.extend(coef)
            ws=regional_weekly(Fr,pred,target,region,'held_out',tie)
            metr=pooled_metrics(Fr,pred,target,ws)
            geo_scores.append(dict(region=region,geography='held_out',model=model,window='45-91',**metr))
            geo_weeks.extend([dict(x,model=model) for x in ws])
            # Only target-region rows; do not write every F row with NaNs.
            if SAVE_COUNTY_PREDICTIONS:
                idx=np.flatnonzero((Fr['tt']>=45)&(Fr['tt']<=91)&target[Fr['ii']])
                pd.DataFrame(dict(fips=c.fips.iloc[Fr['ii'][idx]].to_numpy(),
                    week=Fr['tt'][idx],reentry_event=Fr['y'][idx].astype(int),
                    probability=pred[idx])).to_csv(
                    OUT/'predictions'/f'model_{no:02d}_heldout_{region.replace("/","-")}.csv.gz',
                    index=False,compression='gzip')
        pd.DataFrame(national_scores).to_csv(OUT/'reentry_national_model_metrics.csv',index=False)
        pd.DataFrame(national_weeks).to_csv(OUT/'reentry_national_weekly_hits.csv',index=False)
        pd.DataFrame(geo_scores).to_csv(OUT/'reentry_geographic_regional_metrics.csv',index=False)
        pd.DataFrame(geo_weeks).to_csv(OUT/'reentry_geographic_weekly_hits.csv',index=False)
        pd.DataFrame(all_coeff).to_csv(OUT/'reentry_weekly_coefficients.csv',index=False)
        log(' Saved checkpoint',no,'of 16')
    ns=pd.DataFrame(national_scores)
    gw=pd.DataFrame(geo_weeks)
    gm=pd.DataFrame(geo_scores)
    if len(ns)!=32 or len(gm)!=160:raise RuntimeError('Incomplete 16-model outputs')
    # All model arms must see identical observed reentry outcomes and budgets.
    expected=sum(int(event[:,w].sum()) for w in HOLDOUT_WEEKS)
    if not all(ns.events==expected):raise RuntimeError('National reentry denominator differs across models')
    total=[]
    for (mod,arm),d in gm.groupby(['model','geography']):
        if len(d)!=5 or d.events.sum()!=expected:
            raise RuntimeError('Regional reentry denominator mismatch '+mod+'/'+arm)
        total.append(dict(model=mod,geography=arm,events=expected,
           hit10=int(d.hit10.sum()),hit25=int(d.hit25.sum()),
           capture10=100*d.hit10.sum()/expected,
           capture25=100*d.hit25.sum()/expected,
           note='regional AUCs in reentry_geographic_regional_metrics.csv'))
    summary=pd.DataFrame(total).sort_values(['geography','capture25'],ascending=[True,False])
    summary.to_csv(OUT/'reentry_geographic_aggregate_45_91.csv',index=False)
    national_diff=paired_national(national_weeks)
    national_diff.to_csv(OUT/'reentry_national_paired_95CI.csv',index=False)
    geographic_diff=paired_summary(geo_weeks)
    geographic_diff.to_csv(OUT/'reentry_geographic_paired_95CI.csv',index=False)
    main_n=ns[ns.scale=='cal'].sort_values('capture25',ascending=False)
    main_n.to_csv(OUT/'reentry_national_calibrated_45_91.csv',index=False)
    log('\nNATIONAL, 45-91 (CALIBRATED)\n',main_n[['model','events','hit10','capture10','hit25','capture25','auc']].to_string(index=False))
    log('\nREGIONAL, 45-91 (WITHIN-REGION RANKINGS)\n',summary.to_string(index=False))
    log('\nSAVED:',OUT)
    log('REENTRY event count:',expected,'vs original first-ever count: 190.')
    log('Do NOT reuse 190 as the reentry denominator. Full tables above are exploratory.')

if __name__=='__main__':
    main()
