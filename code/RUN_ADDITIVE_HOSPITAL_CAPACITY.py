# -*- coding: utf-8 -*-
"""Additive hospital-capacity sensitivity for the MeaslesUS paper.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / 'ks_latest'
HOSPITAL_CSV = None  # e.g. r'C:\Users\...\MeaslesUS\hospital_bed_audit\hifld_hospitals_raw.csv'
OUTPUT = ROOT / 'hospital_additive_sensitivity'
HCS_A_GRID = (0.5, 1.0)
HCS_RHO_GRID = (50.0, 100.0, 200.0)
HCS_PSEUDO_BEDS = 1.0
GAMMA, TAU, PCS_A, PCS_RHO = 1.5, 3.0, 0.5, 100.0
FIT_START, HOLDOUT_START, EVAL_END = 8, 45, 91
REFIT_STEP = 1  # weekly as in the main national model
BOOT_CAPTURE, BOOT_AUC = 2000, 300
SEED = 20261117


def panel_fips(series):
    return (pd.Series(series).astype(str).str.strip()
            .str.replace(r'\.0$', '', regex=True).str.zfill(5).to_numpy())


def hospital_path():
    if HOSPITAL_CSV:
        p = Path(HOSPITAL_CSV)
        if not p.is_file():
            raise FileNotFoundError(f'HOSPITAL_CSV does not exist: {p}')
        return p
    names = ('hifld_hospitals_raw.csv', 'hifld_hospitals_downloaded.csv',
             'hospitals_hifld.csv', 'hospital_beds_county.csv')
    for folder in (ROOT/'hospital_bed_audit', ROOT/'hospital_vs_pharmacy_paper',
                   ROOT, ROOT/'code'/'data'):
        for name in names:
            p = folder/name
            if p.is_file(): return p
    raise FileNotFoundError(
        'No HIFLD CSV found. Run your earlier hospital sensitivity script to '
        'obtain hospital_bed_audit/hifld_hospitals_raw.csv or set HOSPITAL_CSV.')


def load_beds(path, fips):
    x = pd.read_csv(path, dtype=str, low_memory=False)
    x.columns = [k.strip().upper() for k in x.columns]
    cf = next((k for k in ('COUNTYFIPS','COUNTY_FIPS','FIPS','GEOID') if k in x), None)
    cb = next((k for k in ('BEDS','BED_COUNT','HOSPITAL_BEDS','TOTAL_BEDS') if k in x), None)
    if cf is None or cb is None:
        raise ValueError('HIFLD input needs county FIPS and hospital BEDS columns')
    x['FIPS5'] = panel_fips(x[cf])
    x = x[x.FIPS5.str.fullmatch(r'\d{5}', na=False)].copy()
    if 'COUNTRY' in x:
        x = x[x.COUNTRY.fillna('USA').str.upper().str.strip().isin(
            ('USA','US','UNITED STATES'))].copy()
    if 'TYPE' in x:
        x = x[x.TYPE.fillna('').str.upper().str.contains(
            'GENERAL ACUTE|CRITICAL ACCESS', regex=True)].copy()
    if 'STATUS' in x:
        x = x[~x.STATUS.fillna('').str.upper().str.contains(
            'CLOSED|INACTIVE', regex=True)].copy()
    beds_raw = pd.to_numeric(x[cb], errors='coerce')
    x['beds_valid'] = beds_raw.where(np.isfinite(beds_raw) & (beds_raw >= 0), 0.0)
    by_county = x.groupby('FIPS5').beds_valid.sum()
    bed = by_county.reindex(fips).fillna(0.0).to_numpy(dtype=float)
    info = pd.DataFrame({'fips':fips,'listed_beds':bed,
                         'has_qualifying_facility':np.isin(fips,by_county.index)})
    if bed.sum() <= 0:
        raise ValueError('No valid hospital beds linked to panel county FIPS')
    print(f'Beds: {bed.sum():,.0f}; panel counties with hospitals: '
          f'{info.has_qualifying_facility.sum()}/{len(fips)}', flush=True)
    return bed,info


class PanelData:
    def __init__(self):
        for name in ('c.pkl','cw.npy','D.npy','ends.pkl'):
            if not (PANEL/name).is_file():
                raise FileNotFoundError(f'Missing {PANEL/name}. Need the original project data.')
        c = pd.read_pickle(PANEL/'c.pkl')
        cw = np.asarray(np.load(PANEL/'cw.npy'),dtype=float)
        D = np.asarray(np.load(PANEL/'D.npy'),dtype=float)
        self.ends = pd.to_datetime(pd.read_pickle(PANEL/'ends.pkl'))
        n,W = cw.shape
        if n != len(c) or D.shape != (n,n) or len(self.ends) != W:
            raise ValueError('Inconsistent panel dimensions')
        if np.any(cw < 0) or not np.isfinite(cw).all():
            raise ValueError('Invalid weekly case counts')
        if not np.isfinite(D).all() or np.any(D < 0):
            raise ValueError('Invalid county-to-county distance matrix')
        self.n,self.W = n,W
        self.fips = panel_fips(c['fips'])
        self.pop = pd.to_numeric(c['E_TOTPOP'],errors='coerce').to_numpy(dtype=float)/1e5
        if (self.pop<=0).any() or not np.isfinite(self.pop).all():
            raise ValueError('Population must be positive and finite')
        cum = np.concatenate([np.zeros((n,1)),np.cumsum(cw,axis=1)],axis=1)
        # A risk-set row is present up to and including the first case week.
        self.t,self.i = np.where(~(cum>0).T)
        self.valid = self.t < W
        first = np.where((cw>0).any(axis=1), (cw>0).argmax(axis=1), -1)
        self.y = (first[self.i] == self.t).astype(int)
        self.P = self.pop[self.i]
        self.tie = np.random.default_rng(1).random(len(self.t))
        state = c['state'].astype(str) if 'state' in c else pd.Series(['']*n)
        self.txnmks = state.isin(['TX','NM','KS']).to_numpy()[self.i]
        beds,self.bed_audit = load_beds(hospital_path(),self.fips)
        R = np.zeros((n,W+1),dtype=float)
        for s in range(1,9):
            R[:,s:] += cw[:,:W+1-s]*np.exp(-(s-1)/TAU)
        K=1e3*(D+10.0)**(-GAMMA)
        np.fill_diagonal(K,0)
        self.DG=(K@R).astype(np.float32)[self.i,self.t].astype(float)
        del K
        def exposure(dest,a,rho):
            attr=np.asarray(dest,dtype=float)**a
            weights=attr[:,None]*np.exp(-D/rho)
            np.fill_diagonal(weights,0)
            weights /= (weights.sum(axis=0)+attr)[None,:]
            ans=(weights@R).astype(np.float32)[self.i,self.t].astype(float)
            return ans
        self.PCS=exposure(self.pop,PCS_A,PCS_RHO)
        self.HCS={ (a,rho):exposure(beds+HCS_PSEUDO_BEDS,a,rho)
                   for a in HCS_A_GRID for rho in HCS_RHO_GRID }
        print(f'Panel: {n} counties, {W} weeks, '
              f'{self.y[self.valid].sum()} first events',flush=True)


def hazard(th,M,rows,hcs=None):
    base=(M.P[rows]**th[3] *
          (np.exp(th[0])+np.exp(th[1])*M.DG[rows]) +
          np.exp(th[2])*M.PCS[rows])
    if hcs is not None:
        base=base+np.exp(th[4])*hcs[rows]
    return base


def fit(M,rows,hcs=None,initial=None):
    if M.y[rows].sum()<1:
        raise ValueError('Need at least one training event')
    lower=[-16.,-16.,-16.,0.]
    upper=[0.,4.,4.,2.]
    start=[-9.,-5.,-5.,.6]
    if hcs is not None:
        lower.append(-16.);upper.append(4.);start.append(-8.)
    if initial is not None: start=initial
    start=np.clip(np.asarray(start,dtype=float),lower,upper)
    y=M.y[rows]
    def loss(th):
        lam=hazard(th,M,rows,hcs)
        p=np.clip(-np.expm1(-lam),1e-12,1-1e-9)
        return (-np.sum(y*np.log(p)+(1-y)*np.log1p(-p)) +
                .05*(th[3]-1.)**2)
    opt=minimize(loss,start,method='L-BFGS-B',bounds=list(zip(lower,upper)),
                 options={'maxiter':600,'ftol':1e-10})
    if not np.isfinite(opt.fun): raise RuntimeError('Nonfinite optimization loss')
    if not opt.success: warnings.warn(str(opt.message))
    return opt.x,float(opt.fun),bool(opt.success)


def rolling_predictions(M,hcs):
    p0=np.full(len(M.t),np.nan)
    p1=np.full(len(M.t),np.nan)
    history=[]; prev0=None;prev1=None
    for t0 in range(FIT_START,M.W,REFIT_STEP):
        train=np.where(M.valid & (M.t<t0))[0]
        test=np.where(M.valid & (M.t>=t0) & (M.t<min(t0+REFIT_STEP,M.W)))[0]
        if not len(test): continue
        prev0,loss0,ok0=fit(M,train,initial=prev0)
        prev1,loss1,ok1=fit(M,train,hcs,initial=prev1)
        p0[test]=-np.expm1(-hazard(prev0,M,test))
        p1[test]=-np.expm1(-hazard(prev1,M,test,hcs))
        history.extend([{'week':t0,'model':'DG+PCS','NLL':loss0,'converged':ok0,
                         'train_events':int(M.y[train].sum()),**dict(zip(
                             ['ln_mu','ln_kD','ln_kPCS','alpha'],prev0))},
                        {'week':t0,'model':'DG+PCS+HCS','NLL':loss1,'converged':ok1,
                         'train_events':int(M.y[train].sum()),**dict(zip(
                             ['ln_mu','ln_kD','ln_kPCS','alpha','ln_kHCS'],prev1))}])
        if t0%5==0 or t0==M.W-1:
            print('Completed forecast week',t0,flush=True)
    return {'DG+PCS':p0,'DG+PCS+HCS':p1},pd.DataFrame(history)


def recalibrate(M,p):
    # Same four-week historical hazard multiplier used in earlier hospital script.
    q=np.full(len(p),np.nan)
    lam=-np.log1p(-np.clip(p,0,1-1e-12))
    for grp in (True,False):
        eligible=(M.txnmks==grp)&np.isfinite(p)&M.valid
        for t0 in range(FIT_START,M.W,4):
            block=eligible&(M.t>=t0)&(M.t<min(t0+4,M.W))
            past=eligible&(M.t<t0)
            scale=1.
            if t0-FIT_START>=12 and past.any() and p[past].sum()>0:
                scale=M.y[past].sum()/p[past].sum()
            q[block]=-np.expm1(-scale*lam[block])
    return q


def stats(M,preds):
    mask=M.valid & (M.t>=HOLDOUT_START) & (M.t<=EVAL_END)
    for p in preds.values(): mask &= np.isfinite(p)
    indices=np.where(mask)[0]
    weeks=[]
    for t in sorted(np.unique(M.t[indices])):
        r=indices[M.t[indices]==t]
        row={'week':int(t),'week_end':str(M.ends[t].date()),
             'eligible_counties':len(r),'events':int(M.y[r].sum())}
        for name,p in preds.items():
            order=np.lexsort((M.tie[r],-p[r]))
            for fraction,tag in ((.10,'10'),(.25,'25')):
                k=max(1,int(np.ceil(fraction*len(r))))
                row[f'{name}_top{tag}_hits']=int(M.y[r][order[:k]].sum())
        weeks.append(row)
    weekly=pd.DataFrame(weeks)
    events=int(weekly.events.sum())
    summary=[]
    for name,p in preds.items():
        summary.append({'model':name,'weeks':len(weekly),'county_weeks':len(indices),
                        'events':events,'AUC_raw':roc_auc_score(M.y[indices],p[indices]),
                        'AUC_calibrated':roc_auc_score(M.y[indices],recalibrate(M,p)[indices]),
                        'top10_hits':int(weekly[f'{name}_top10_hits'].sum()),
                        'top25_hits':int(weekly[f'{name}_top25_hits'].sum()),
                        'top10_pct':100*weekly[f'{name}_top10_hits'].sum()/events,
                        'top25_pct':100*weekly[f'{name}_top25_hits'].sum()/events})
    summary=pd.DataFrame(summary)
    return summary,weekly,mask


def paired_bootstrap(M,preds,weekly,mask):
    rng=np.random.default_rng(SEED)
    m=len(weekly)
    samples=rng.integers(m,size=(BOOT_CAPTURE,m))
    diff=[]
    ev=weekly.events.to_numpy()
    d=ev[samples].sum(axis=1)
    for tag in ('10','25'):
        a=weekly[f'DG+PCS+HCS_top{tag}_hits'].to_numpy()
        b=weekly[f'DG+PCS_top{tag}_hits'].to_numpy()
        bs=100*(a[samples].sum(axis=1)-b[samples].sum(axis=1))/np.where(d>0,d,np.nan)
        bs=bs[np.isfinite(bs)]
        diff.append({'metric':f'top{tag} capture (percentage points)',
                     'additive_minus_baseline':100*(a.sum()-b.sum())/ev.sum(),
                     'lower95':np.percentile(bs,2.5),'upper95':np.percentile(bs,97.5)})
    for score_label,transformed in [('raw',preds),
        ('calibrated',{k:recalibrate(M,v) for k,v in preds.items()})]:
        inds=[np.where(mask&(M.t==t))[0] for t in weekly.week]
        yy=M.y[mask]
        base=transformed['DG+PCS']; add=transformed['DG+PCS+HCS']
        true=roc_auc_score(yy,add[mask])-roc_auc_score(yy,base[mask])
        boot=[]
        rng2=np.random.default_rng(SEED+100)
        for _ in range(BOOT_AUC):
            ix=np.concatenate([inds[j] for j in rng2.integers(m,size=m)])
            if len(np.unique(M.y[ix]))<2: continue
            boot.append(roc_auc_score(M.y[ix],add[ix])-roc_auc_score(M.y[ix],base[ix]))
        diff.append({'metric':f'AUC {score_label}',
                     'additive_minus_baseline':true,
                     'lower95':np.percentile(boot,2.5),
                     'upper95':np.percentile(boot,97.5)})
    return pd.DataFrame(diff)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    M=PanelData()
    train=np.where(M.valid & (M.t<HOLDOUT_START))[0]
    choice=[]
    print('Selecting additive HCS decay parameters using development weeks 0-44 only ...',flush=True)
    for key,feature in M.HCS.items():
        _,loss,ok=fit(M,train,hcs=feature)
        choice.append((loss,key,ok))
    best=min(choice,key=lambda z:z[0])
    hcs=M.HCS[best[1]]
    print('Selected additive HCS a/rho:',best[1],flush=True)
    predictions,coefs=rolling_predictions(M,hcs)
    summary,weekly,mask=stats(M,predictions)
    contrasts=paired_bootstrap(M,predictions,weekly,mask)
    summary.to_csv(OUTPUT/'holdout_metrics.csv',index=False)
    weekly.to_csv(OUTPUT/'weekly_capture.csv',index=False)
    contrasts.to_csv(OUTPUT/'paired_bootstrap_differences.csv',index=False)
    coefs.to_csv(OUTPUT/'weekly_coefficients.csv',index=False)
    M.bed_audit.to_csv(OUTPUT/'hospital_county_coverage.csv',index=False)
    pd.DataFrame({'a':[x[1][0] for x in choice],
                  'rho_km':[x[1][1] for x in choice],
                  'training_NLL':[x[0] for x in choice],
                  'converged':[x[2] for x in choice]}).to_csv(
                  OUTPUT/'development_hcs_selection.csv',index=False)
    rows=np.where(mask)[0]
    pd.DataFrame({'fips':M.fips[M.i[rows]],'week':M.t[rows],
                  'first_report':M.y[rows],
                  **{k:v[rows] for k,v in predictions.items()}}).to_csv(
                  OUTPUT/'holdout_predictions.csv.gz',index=False,compression='gzip')
    paper_match=(M.n==2153 and int(summary.events.iloc[0])==190 and len(weekly)==47)

if __name__ == '__main__':
    main()
