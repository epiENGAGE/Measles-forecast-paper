# -*- coding: utf-8 -*-
"""MeaslesUS: fully matched DG-PCS vs DG-pharmacy vs DG-hospital analysis.

Place this file in MeaslesUS/code and click Spyder Run > Run (F5 also works).
No command line arguments; no modification to existing models, databases or data.

INPUTS IN MeaslesUS:
  ks_latest/c.pkl, cw.npy, D.npy, ends.pkl
  county_to_county_pharmacy_counts.csv (or choose the file in a dialog)
  hospital_bed_audit/hifld_hospitals_raw.csv (from the prior hospital run)
  OR provide a historical hospital file by setting HOSPITAL_CSV below.

Three models, ALL using the same population + distance gravity:
    DG-PCS: population-distance destination weights (paper reference)
    DG-MCS: empirical pharmacy origin/destination weights (paper comparator)
    DG-HCS: hospital-bed-weighted POTENTIAL destinations (new sensitivity)

This is a retrospective, exploratory sensitivity analysis on the FINAL panel,
not real-time archival replay, NOT actual hospital patient mobility, and NOT a
replication of undocumented historical AUCs. Check source vintage: if HIFLD data
were updated after the target year, disclose that retrospective look-ahead.

OUTPUTS: MeaslesUS/hospital_vs_pharmacy_paper/
    01_headline_metrics.csv
    02_paired_differences.csv
    03_weekly_capture.csv
    04_fitted_parameters.csv
    05_hospital_coverage.csv
    06_paper_ready_text.txt
    07_boss_reply.txt
    08_data_and_design_notes.txt
    09_row_predictions.csv.gz

Requires numpy, pandas, scipy, scikit-learn (standard Anaconda).
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json
import urllib.request
import urllib.parse
import warnings
import time
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

# ======================= EDITABLE SETTINGS =========================
ROOT = Path(__file__).resolve().parent.parent     # if script is inside MeaslesUS/code
PANEL = 'ks_latest'                               # same panel as paper
PHARMACY_CSV = ''                                # blank = auto-find in project
HOSPITAL_CSV = ''                                # blank = use last hospital audit file
OUTPUT = ROOT / 'hospital_vs_pharmacy_paper'
HOSPITAL_KIND = 'acute_and_critical'            # match previous hospital audit
HOSPITAL_PSEUDO_BEDS = 1.0                     # 1 pseudo-bed avoids zero-weight counties
HOSPITAL_A = (0.5, 1.0)                        # selected on weeks 0..44 ONLY
HOSPITAL_RHO_KM = (50.0, 100.0, 200.0)         # selected on weeks 0..44 ONLY
# Structural hyperparameters PRESELECTED in manuscript development weeks 0..44.
GAMMA = 1.5
TAU = 3.0
PCS_A = 0.5
PCS_RHO_KM = 100.0
DEVELOPMENT_END = 45                          # holdout starts at t=45
FIT_START_WEEK = 8
REFIT_STEP_WEEKS = 4
FOCAL_STATES = ('TX', 'NM', 'KS')
BOOTSTRAP_WEEKS = 2000                        # paired top-k differences
BOOTSTRAP_AUC_WEEKS = 400                     # paired AUC differences
SEED = 20261101
# ===================================================================

HIFLD_URL = ('https://services.arcgis.com/XG15cJAlne2vxtgt/'
             'ArcGIS/rest/services/Hospitals_hifld/FeatureServer/0/query')


def fips_series(series):
    return (pd.Series(series).astype(str).str.strip()
            .str.replace(r'\.0$', '', regex=True).str.zfill(5))


def find_file(explicit, dirs, names, label, dialog=True):
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f'{label} path not found: {p}')
        return p
    for d in dirs:
        for name in names:
            p = d / name
            if p.is_file():
                return p
    if dialog:
        try:
            from tkinter import Tk, filedialog
            root = Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            chosen = filedialog.askopenfilename(title=f'Select {label}',
                                                initialdir=str(ROOT),
                                                filetypes=[('CSV files', '*.csv')],
                                                parent=root)
            root.destroy()
            if chosen:
                return Path(chosen)
        except Exception as e:
            print(f'File selection dialog unavailable: {e}', flush=True)
    raise FileNotFoundError(f'{label} not found. Place the CSV in {ROOT}')


def hifld_download():
    """Only used if the already downloaded hospital CSV cannot be found."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for offset in range(0, 30000, 1000):
        params = dict(f='json', where='1=1', outFields='*',
                      returnGeometry='false', resultOffset=offset,
                      resultRecordCount=1000, orderByFields='OBJECTID ASC')
        req = urllib.request.Request(HIFLD_URL + '?' + urllib.parse.urlencode(params),
                                     headers={'User-Agent': 'MeaslesUS-paper-audit/1.0'})
        with urllib.request.urlopen(req, timeout=45) as r:
            resp = json.load(r)
        if 'error' in resp:
            raise RuntimeError(f'HIFLD service error: {resp["error"]}')
        chunk = [f['attributes'] for f in resp.get('features', [])]
        frames.extend(chunk)
        if len(chunk) < 1000:
            break
    if not frames:
        raise ValueError('HIFLD returned no records; supply a hospital CSV.')
    df = pd.DataFrame(frames)
    if not {'COUNTYFIPS', 'BEDS'}.issubset(df.columns):
        raise ValueError('Unexpected HIFLD fields: ' + ', '.join(df.columns))
    p = OUTPUT / 'hifld_hospitals_downloaded.csv'
    df.to_csv(p, index=False)
    print('Downloaded and archived', len(df), 'HIFLD facility records:', p, flush=True)
    return p


def choose_hospital():
    if HOSPITAL_CSV:
        return find_file(HOSPITAL_CSV, [], [], 'hospital capacity data', False)
    for d in [ROOT / 'hospital_bed_audit', ROOT, ROOT / 'code' / 'data', OUTPUT]:
        for nm in ('hifld_hospitals_raw.csv', 'hospitals_hifld.csv',
                   'hospital_beds_county.csv', 'Hospitals.csv',
                   'hifld_hospitals_downloaded.csv'):
            p = d / nm
            if p.is_file():
                return p
    try:
        return hifld_download()
    except Exception as e:
        print('Automatic HIFLD retrieval failed:', e, flush=True)
        return find_file('', [], [], 'HIFLD or county hospital-bed CSV')


def load_hospital_beds(path, cfips):
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df.columns = [x.strip().upper() for x in df.columns]
    col_f = next((x for x in ('COUNTYFIPS', 'COUNTY_FIPS', 'FIPS', 'GEOID')
                  if x in df.columns), None)
    col_b = next((x for x in ('BEDS', 'BED_COUNT', 'HOSPITAL_BEDS', 'TOTAL_BEDS')
                  if x in df.columns), None)
    if not col_f or not col_b:
        raise ValueError('Hospital CSV requires COUNTYFIPS and BEDS: ' + ','.join(df.columns))
    df['FIPS5'] = fips_series(df[col_f]).to_numpy()
    df = df[df.FIPS5.str.fullmatch(r'\d{5}', na=False)].copy()
    if 'COUNTRY' in df.columns:
        df = df[df.COUNTRY.fillna('USA').str.upper().str.strip().isin(
            ('USA', 'US', 'UNITED STATES'))].copy()
    if 'TYPE' in df.columns and HOSPITAL_KIND == 'acute_and_critical':
        df = df[df.TYPE.fillna('').str.upper().str.contains(
            'GENERAL ACUTE|CRITICAL ACCESS', regex=True)].copy()
    if 'STATUS' in df.columns:
        df = df[~df.STATUS.fillna('').str.upper().str.contains(
            'CLOSED|INACTIVE', regex=True)].copy()
    df['BED_VALID'] = pd.to_numeric(df[col_b], errors='coerce')
    df['VALID'] = np.isfinite(df.BED_VALID) & (df.BED_VALID >= 0)
    df['BED_KNOWN'] = df.BED_VALID.where(df.VALID, 0.0)
    by_fips = df.groupby('FIPS5', as_index=True).agg(
        listed_beds=('BED_KNOWN', 'sum'),
        listed_facilities=('FIPS5', 'size'),
        missing_bed_facilities=('VALID', lambda v: int((~v).sum())),
    )
    in_panel = by_fips.reindex(cfips)
    missing_facility = in_panel.listed_facilities.isna()
    bed_count = in_panel.listed_beds.fillna(0.0).to_numpy(dtype=float)
    qc = pd.DataFrame([
        {'measure': 'hospital_records_selected', 'value': len(df)},
        {'measure': 'hospital_counties_selected', 'value': len(by_fips)},
        {'measure': 'hospital_facilities_with_invalid_or_unknown_beds',
         'value': int((~df.VALID).sum())},
        {'measure': 'panel_counties', 'value': len(cfips)},
        {'measure': 'panel_counties_no_listed_facility', 'value': int(missing_facility.sum())},
        {'measure': 'panel_counties_with_missing_facility_beds',
         'value': int((in_panel.missing_bed_facilities.fillna(0) > 0).sum())},
        {'measure': 'total_panel_LISTED_beds', 'value': int(bed_count.sum())},
        {'measure': 'pseudo_bed_floor_per_county', 'value': HOSPITAL_PSEUDO_BEDS},
    ])
    if bed_count.sum() <= 0:
        raise ValueError('No known nonnegative hospital beds matched model counties!')
    print('Hospital panel coverage:', len(cfips) - int(missing_facility.sum()),
          '/', len(cfips), 'counties with a listed facility;',
          int(bed_count.sum()), 'recorded beds', flush=True)
    return bed_count, qc


class Panel:
    def __init__(self, tag, pharmacy_file, hospital_file):
        base = ROOT / tag
        files = ['c.pkl', 'cw.npy', 'D.npy', 'ends.pkl']
        missing = [f for f in files if not (base/f).is_file()]
        if missing:
            raise FileNotFoundError(f'Missing model panel in {base}: {missing}')
        self.c = pd.read_pickle(base/'c.pkl')
        self.cw = np.asarray(np.load(base/'cw.npy'), dtype=float)
        D = np.asarray(np.load(base/'D.npy'), dtype=float)
        self.ends = pd.to_datetime(pd.read_pickle(base/'ends.pkl'))
        n, W = self.cw.shape
        self.n, self.W = n, W
        if len(self.c) != n or D.shape != (n,n) or len(self.ends) != W:
            raise ValueError(f'Panel inconsistency: c={len(self.c)}, cw={self.cw.shape}, D={D.shape}, ends={len(self.ends)}')
        if not np.all(np.isfinite(self.cw)) or (self.cw<0).any():
            raise ValueError('Non-finite or negative counts in panel cw.npy')
        if not (np.isfinite(D).all() and (D >= 0).all()):
            raise ValueError('Invalid distance matrix D.npy')
        self.cfips = fips_series(self.c['fips']).to_numpy()
        if len(set(self.cfips)) != n:
            raise ValueError('Duplicate county FIPS in panel')
        self.pop = pd.to_numeric(self.c['E_TOTPOP'], errors='coerce').to_numpy(dtype=float) / 1e5
        if (self.pop <= 0).any() or not np.isfinite(self.pop).all():
            raise ValueError('Missing/nonpositive county population')
        self.cum = np.concatenate([np.zeros((n,1)), np.cumsum(self.cw, axis=1)], axis=1)
        self.ever = self.cum > 0
        fw = np.where((self.cw>0).any(axis=1), (self.cw>0).argmax(axis=1), -1)
        self.tt, self.ii = np.where(~self.ever.T)
        self.y = (fw[self.ii] == self.tt).astype(float)
        self.lab = self.tt < W
        states = (self.c.state if 'state' in self.c else
                  pd.Series(['']*n, index=self.c.index))
        self.reg = states.isin(FOCAL_STATES).to_numpy()[self.ii]
        self.P = self.pop[self.ii]
        self.tie = np.random.default_rng(1).random(len(self.tt))
        if self.y[self.lab].sum() < 2:
            raise ValueError('Too few outcome events in panel')

        self.beds, self.hospital_qc = load_hospital_beds(hospital_file, self.cfips)
        self.pharm_prob, self.pharmacy_qc = self._load_pharmacy(pharmacy_file)
        self.exposures(D)

    def _load_pharmacy(self, file):
        from scipy.sparse import csr_matrix
        ph = pd.read_csv(file, dtype={'origin_county':str, 'dest_county':str},
                         usecols=['origin_county', 'dest_county', 'visitor_count'])
        ph['source'] = fips_series(ph.origin_county).to_numpy()
        ph['destination'] = fips_series(ph.dest_county).to_numpy()
        ph['visits'] = pd.to_numeric(ph.visitor_count, errors='coerce').fillna(0)
        ph = ph[ph.visits > 0].copy()
        if not len(ph):
            raise ValueError('No positive pharmacy OD flows')
        den = ph.groupby('source', sort=False).visits.sum()  # nationally, incl LOCAL
        inds = {f:i for i,f in enumerate(self.cfips)}
        cross = ph[ph.source != ph.destination]
        ii = cross.source.map(inds)
        jj = cross.destination.map(inds)
        ok = ii.notna() & jj.notna()
        vals = cross.loc[ok, 'visits'].to_numpy(dtype=float)
        origins = cross.loc[ok,'source']
        vals /= origins.map(den).to_numpy(dtype=float)
        mat = csr_matrix((vals, (ii[ok].astype(int).to_numpy(),
                                  jj[ok].astype(int).to_numpy())),
                         shape=(self.n, self.n))
        mat.sum_duplicates(); mat.setdiag(0); mat.eliminate_zeros()
        if mat.nnz == 0:
            raise ValueError('Pharmacy OD file has NO matched intercounty links!')
        qc = pd.DataFrame([
            {'measure':'national_pharmacy_positive_OD_rows','value':len(ph)},
            {'measure':'national_pharmacy_source_counties','value':ph.source.nunique()},
            {'measure':'panel_pharmacy_intercounty_links','value':mat.nnz},
            {'measure':'panel_counties_with_any_pharmacy_origin_flows',
             'value':int(np.isin(self.cfips,den.index).sum())},
        ])
        print('Pharmacy matched panel OD links:', mat.nnz, flush=True)
        return mat, qc

    def exposures(self, D):
        n, W = self.n, self.W
        R = np.zeros((n, W+1), dtype=float)
        for lag in range(1,9):
            # source cases from week t-lag, predicts week t
            weight = np.exp(-(lag-1)/TAU)
            R[:,lag:] += self.cw[:, :W+1-lag] * weight

        K = 1e3 * (D+10.0)**(-GAMMA)
        np.fill_diagonal(K, 0)
        dg = (K @ R).astype(np.float32)
        self.DG = dg[self.ii,self.tt].astype(float)
        del K, dg

        def care(pop_or_beds, a, rho):
            # Destination i=row, source j=column. Denominator includes local option.
            attr = np.asarray(pop_or_beds,dtype=float)**a
            A = attr[:,None] * np.exp(-D/rho)
            np.fill_diagonal(A,0.0)
            den = A.sum(axis=0) + attr
            if np.any(den <= 0):
                raise ValueError('Care destination model has a zero denominator')
            A /= den[None,:]
            Z = (A @ R).astype(np.float32)
            return Z[self.ii,self.tt].astype(float)

        self.PCS = care(self.pop, PCS_A, PCS_RHO_KM)
        # Pharmacy mat has j->i in rows/cols, so TRANSPOSE for source-case exposure.
        self.MCS = (self.pharm_prob.T @ R).astype(np.float32)[self.ii,self.tt].astype(float)
        cap = self.beds + HOSPITAL_PSEUDO_BEDS
        self.HCS = {}
        for a in HOSPITAL_A:
            for rho in HOSPITAL_RHO_KM:
                self.HCS[(a,rho)] = care(cap,a,rho)
        del R


def hazard(th, DG, care, pop):
    lm, lkdg, lkcare, alpha = th
    return pop**alpha * (np.exp(lm) + np.exp(lkdg)*DG) + np.exp(lkcare)*care


def fit(M, rows, care, x0=None):
    if not len(rows) or M.y[rows].sum() < 1:
        raise ValueError('Training rows contain no first-case events')
    lo=np.array([-16.,-16.,-16.,0.]); hi=np.array([0.,4.,4.,2.])
    x0=np.array([-9.,-5.,-5.,.6]) if x0 is None else np.asarray(x0,dtype=float)
    x0=np.clip(x0,lo,hi)
    g = M.DG[rows]; c=care[rows]; p=M.P[rows]; y=M.y[rows]
    def obj(th):
        lam = hazard(th,g,c,p)
        prob = np.clip(-np.expm1(-lam),1e-12,1-1e-9)
        return (-np.sum(y*np.log(prob)+(1-y)*np.log1p(-prob))
                + 0.05*(th[3]-1.0)**2)
    r = minimize(obj,x0,method='L-BFGS-B',
                 bounds=list(zip(lo,hi)), options={'maxiter':600,'ftol':1e-10})
    if not np.isfinite(r.fun):
        raise RuntimeError('Optimization returned nonfinite objective')
    if not r.success:
        warnings.warn('Optimizer warning (check convergence): '+str(r.message))
    return np.asarray(r.x,dtype=float),float(r.fun),bool(r.success)


def probability(M, th, care, indices):
    return -np.expm1(-hazard(th,M.DG[indices],care[indices],M.P[indices]))


def calibrate(M, p):
    # Identical rolling multiplicative hazard recalibration to model.py.
    q=np.full_like(p,np.nan)
    for grp in (True,False):
        gm=(M.reg==grp)&np.isfinite(p)
        if not gm.any(): continue
        lam=-np.log1p(-np.clip(p,0,1-1e-12))
        for t0 in range(FIT_START_WEEK,M.W,REFIT_STEP_WEEKS):
            block=gm&(M.tt>=t0)&(M.tt<min(t0+REFIT_STEP_WEEKS,M.W))
            past=gm&(M.tt<t0)&M.lab
            scale=1.0
            if t0-FIT_START_WEEK>=12 and past.sum() and p[past].sum()>0:
                scale=M.y[past].sum()/p[past].sum()
            q[block]=-np.expm1(-scale*lam[block])
    return q


def week_table(M, scores, mask):
    result=[]
    allfinite=np.ones(len(M.tt),dtype=bool)
    for sc in scores.values():
        allfinite &= np.isfinite(sc)
    select=mask&allfinite
    for t in sorted(set(M.tt[select])):
        idx=np.where(select&(M.tt==t))[0]
        if not len(idx): continue
        row={'week_index':int(t),'week_end':str(pd.Timestamp(M.ends[t]).date()),
             'counties_eligible':len(idx),'events':int(M.y[idx].sum())}
        for name,sc in scores.items():
            order=np.lexsort((M.tie[idx],-sc[idx]))
            y=M.y[idx]
            for frac,lab in ((.10,'10'),(.25,'25')):
                k=max(1,int(np.ceil(frac*len(idx))))
                row[f'{name}_hits{lab}']=int(y[order[:k]].sum())
        result.append(row)
    if not result: raise ValueError('No matched evaluation weeks')
    return pd.DataFrame(result),select


def aggregate_metrics(M,scores,mask,design):
    wt,sel=week_table(M,scores,mask)
    ev=int(wt.events.sum())
    if ev<2: raise ValueError('Too few events in matched design '+design)
    rec=[]
    for name,sc in scores.items():
        auc=float(roc_auc_score(M.y[sel],sc[sel]))
        rec.append(dict(design=design,model=name,weeks=len(wt),
                        county_weeks=int(sel.sum()),events=ev,AUC=auc,
                        top10_pct=100*wt[f'{name}_hits10'].sum()/ev,
                        top25_pct=100*wt[f'{name}_hits25'].sum()/ev,
                        predicted_to_observed=float(sc[sel].sum()/ev)))
    wt.insert(0,'design',design)
    return pd.DataFrame(rec),wt,sel


def paired_comparison(M,scores,mask,design):
    week,sel=week_table(M,scores,mask)
    names=list(scores)
    contrasts=[('DG-HCS','DG-PCS'),('DG-HCS','DG-MCS'),('DG-MCS','DG-PCS')]
    m=len(week)
    rng=np.random.default_rng(SEED)
    sampling=rng.integers(0,m,size=(BOOTSTRAP_WEEKS,m))
    event=week.events.to_numpy(dtype=float)
    denom=event[sampling].sum(axis=1)
    good=denom>0
    res=[]
    for a,b in contrasts:
        for label in ('10','25'):
            ca=week[f'{a}_hits{label}'].to_numpy(dtype=float)
            cb=week[f'{b}_hits{label}'].to_numpy(dtype=float)
            diff=100*((ca[sampling].sum(axis=1)-cb[sampling].sum(axis=1)) /
                      np.where(good,denom,np.nan))
            diff=diff[np.isfinite(diff)]
            point=100*(ca.sum()-cb.sum())/event.sum()
            res.append(dict(design=design,contrast=f'{a} minus {b}',
                            metric=f'top{label}_percentage_points',
                            difference=point,lower95=np.percentile(diff,2.5),
                            upper95=np.percentile(diff,97.5),
                            bootstrap_replicates=len(diff)))
    week_indices=np.unique(M.tt[sel])
    row_by_week=[np.where(sel&(M.tt==w))[0] for w in week_indices]
    rng=np.random.default_rng(SEED+1)
    for a,b in contrasts:
        actual=(roc_auc_score(M.y[sel],scores[a][sel])-
                roc_auc_score(M.y[sel],scores[b][sel]))
        boot=[]
        for _ in range(BOOTSTRAP_AUC_WEEKS):
            chosen=rng.integers(0,len(row_by_week),size=len(row_by_week))
            ix=np.concatenate([row_by_week[j] for j in chosen])
            yy=M.y[ix]
            if yy.min()==yy.max(): continue
            boot.append(roc_auc_score(yy,scores[a][ix])-
                        roc_auc_score(yy,scores[b][ix]))
        res.append(dict(design=design,contrast=f'{a} minus {b}',metric='AUC',
                        difference=actual,lower95=np.percentile(boot,2.5),
                        upper95=np.percentile(boot,97.5),
                        bootstrap_replicates=len(boot)))
    return pd.DataFrame(res)


def run_models(M):
    train=np.where(M.lab&(M.tt<DEVELOPMENT_END))[0]
    if M.y[train].sum()<5:
        raise ValueError('Development period contains too few events')
    # HCS structural choices selected ONLY using development weeks 0..44.
    print('Tuning hospital distance and destination-bed exponents on development weeks 0-44...',flush=True)
    choices=[]
    for key,vec in M.HCS.items():
        th,loss,ok=fit(M,train,vec)
        choices.append((loss,key,th,ok))
    loss,hcs_struct,_,_=min(choices,key=lambda v:v[0])
    print(f'Hospital development-selected a={hcs_struct[0]}, rho={hcs_struct[1]} km; NLL={loss:.2f}',flush=True)
    features={'DG-PCS':M.PCS,'DG-MCS':M.MCS,'DG-HCS':M.HCS[hcs_struct]}
    pred={name:np.full(len(M.tt),np.nan) for name in features}
    param=[]
    failed=[]
    prior={name:None for name in features}
    for t0 in range(FIT_START_WEEK,M.W,REFIT_STEP_WEEKS):
        tr=np.where(M.lab&(M.tt<t0))[0]
        te=np.where((M.tt>=t0)&(M.tt<min(t0+REFIT_STEP_WEEKS,M.W)))[0]
        if not len(te): continue
        for name,vec in features.items():
            th,loss,ok=fit(M,tr,vec,x0=prior[name])
            prior[name]=th
            pred[name][te]=probability(M,th,vec,te)
            param.append({'model':name,'refit_at_week':t0,'training_rows':len(tr),
                          'training_events':int(M.y[tr].sum()),
                          'optimizer_converged':ok,'train_NLL':loss,
                          'ln_mu':th[0],'ln_kappa_DG':th[1],
                          'ln_kappa_care':th[2],'alpha':th[3]})
            if not ok: failed.append(f'{name} at t0={t0}')
        print('Refit week',t0,'through',min(t0+REFIT_STEP_WEEKS,M.W)-1,'complete',flush=True)
    return {k:calibrate(M,v) for k,v in pred.items()},pd.DataFrame(param),hcs_struct,failed


def main():
    began=time.time()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    dirs=[ROOT,ROOT/'code',ROOT/'code'/'data',ROOT/'hospital_bed_audit']
    ph_file=find_file(PHARMACY_CSV,dirs,
                      ['county_to_county_pharmacy_counts.csv',
                       'county_to_county_pharmacy_counts(3).csv'],
                      'county-to-county pharmacy OD file')
    hospital_file=choose_hospital()
    print('Project:',ROOT,'\nPanel:',PANEL,'\nPharmacy:',ph_file,
          '\nHospital:',hospital_file,flush=True)
    M=Panel(PANEL,ph_file,hospital_file)
    print('Panel:',M.n,'counties,',M.W,'weeks,',int(M.y[M.lab].sum()),'first-case events',flush=True)
    if M.W <= DEVELOPMENT_END:
        raise ValueError('No held-out weeks after week 44')
    scores,parameters,hcs_choice,fail=run_models(M)
    hold=M.lab&(M.tt>=DEVELOPMENT_END)
    develop=M.lab&(M.tt>=FIT_START_WEEK)&(M.tt<DEVELOPMENT_END)
    metrics=[]; weeks=[]; paired=[]
    for name,mask in [('Forward holdout weeks 45+',hold),
                      ('Development validation weeks 8-44',develop)]:
        r,w,s=aggregate_metrics(M,scores,mask,name)
        metrics.append(r);weeks.append(w)
        paired.append(paired_comparison(M,scores,mask,name))
    tab=pd.concat(metrics,ignore_index=True)
    ptab=pd.concat(paired,ignore_index=True)
    wtab=pd.concat(weeks,ignore_index=True)
    tab.to_csv(OUTPUT/'01_headline_metrics.csv',index=False)
    ptab.to_csv(OUTPUT/'02_paired_differences.csv',index=False)
    wtab.to_csv(OUTPUT/'03_weekly_capture.csv',index=False)
    parameters.to_csv(OUTPUT/'04_fitted_parameters.csv',index=False)
    M.hospital_qc.to_csv(OUTPUT/'05_hospital_coverage.csv',index=False)
    M.pharmacy_qc.to_csv(OUTPUT/'05b_pharmacy_coverage.csv',index=False)
    rowmask=hold|develop
    pd.DataFrame({'fips':M.cfips[M.ii[rowmask]],
                  'week_index':M.tt[rowmask],
                  'forecast_week_end':np.asarray(M.ends,dtype='datetime64[ns]')[np.minimum(M.tt[rowmask],M.W-1)],
                  'first_case_event':M.y[rowmask].astype(int),
                  **{k:scores[k][rowmask] for k in scores}}
                ).to_csv(OUTPUT/'09_row_predictions.csv.gz',index=False,compression='gzip')
    primary=tab[tab.design=='Forward holdout weeks 45+'].set_index('model')
    events=int(primary.loc['DG-PCS','events'])
    paper_panel_match = (M.n == 2153 and events == 190)
    paper_panel_warning = ('' if paper_panel_match else
        f'WARNING: this panel has {M.n} counties and {events} holdout events; '
        'the manuscript reports 2,153 counties and 190 holdout events. '
        'Do not insert these comparisons into the paper until the original panel/version is reconciled.\n\n')
    def fmt(model):
        r=primary.loc[model]
        return (f'AUC {r.AUC:.3f}; top 10% {r.top10_pct:.1f}%; '
                f'top 25% {r.top25_pct:.1f}%')
    contrast=ptab[(ptab.design=='Forward holdout weeks 45+')&
                  (ptab.contrast=='DG-HCS minus DG-PCS')]
    d25=contrast[contrast.metric=='top25_percentage_points'].iloc[0]
    a=round(hcs_choice[0],2);rho=round(hcs_choice[1],2)
    methods=(
        'SUPPLEMENTARY METHODS — EXPLORATORY HOSPITAL-CAPACITY CONNECTIVITY\n'
        'The comparison retained the same 33-state county panel, first-report risk sets, '
        'eight-week exponentially decayed case history, geographic-distance gravity (DG), '
        'four-week rolling coefficient refitting, and holdout starting at week 45 as '
        'the primary retrospective analysis. The reference was DG–PCS; DG–MCS substituted '
        'county-to-county pharmacy visit shares normalized over all destinations, '
        'including same-county and outside-panel visits. For hospital connectivity (HCS), '
        'we summed known nonnegative bed counts for general acute-care and critical-access '
        'hospitals by destination county in the HIFLD registry. Defining B_i as listed '
        f'beds plus a prespecified {HOSPITAL_PSEUDO_BEDS:g}-bed floor, potential destination '
        'weights from reporting county j to county i (i != j) were '
        'piH(j->i) = B_i^a exp(-d_ij/rho) / '
        '[B_j^a + sum_(k != j) B_k^a exp(-d_kj/rho)], with all sums restricted '
        'to the analytic panel as in PCS. Hospital exposure was '
        'HCS_i,t = sum_(j != i) piH(j->i) R_j,t. The alternative hazards were '
        'lambda_i,t = P_i^alpha (mu + kappa_D DG_i,t) + kappa_C C_i,t, '
        'where C is PCS, MCS, or HCS. We retained the manuscript-selected '
        f'gamma={GAMMA}, tau={TAU}, PCS a={PCS_A}, and PCS rho={PCS_RHO_KM:g} km; '
        f'HCS a={a:g}, rho={rho:g} km were selected by penalized likelihood '
        'on development weeks 0–44 only. All hazard coefficients were fitted '
        'separately with the same bounds and weak population-exponent penalty; '
        'forecast probabilities received the same historical rolling hazard '
        'recalibration. AUC and per-week top-decile/top-quartile event capture '
        'were evaluated on identical eligible county-weeks; paired 95% intervals '
        'were obtained by resampling forecast weeks. Hospital beds measure '
        'potential destination capacity, NOT observed patient journeys.\n\n')
    results=(
        'SUPPLEMENTARY RESULTS — FORWARD HOLDOUT (RETROSPECTIVE FINAL PANEL)\n'
        f'In {int(primary.iloc[0].weeks)} held-out weeks, all three models '
        f'were assessed using {int(primary.iloc[0].county_weeks):,} matched county-weeks '
        f'and {events} first-case events. DG–PCS: {fmt("DG-PCS")}. '
        f'DG–MCS (pharmacy): {fmt("DG-MCS")}. '
        f'DG–HCS (hospital capacity): {fmt("DG-HCS")}. '
        'For DG–HCS minus DG–PCS, the difference in top-quartile capture was '
        f'{d25.difference:+.1f} percentage points '
        f'(95% week-bootstrap interval {d25.lower95:+.1f} to {d25.upper95:+.1f}). '
        'All comparisons are exploratory and should not be interpreted as '
        'measured hospital patient travel.\n\n')
    caveat=(
        'REQUIRED PROVENANCE/LIMITATION BEFORE SUBMISSION\n'
        f'Hospital input: {hospital_file}. '
        f'File modified: {datetime.fromtimestamp(hospital_file.stat().st_mtime).isoformat(timespec="seconds")}. '
        'A local file modification date is NOT a hospital registry observation date. '
        'Verify HIFLD facility-data vintage, operating status, bed definitions, '
        'and whether source data were available before the evaluation period. '
        'If the registry was updated during/after 2025–2026, report this as '
        'a retrospective exploratory capacity analysis with possible predictor '
        'look-ahead, NOT a fully prospective out-of-sample input comparison. '
        'Counties missing from HIFLD are assigned zero LISTED beds (not verified '
        'zero healthcare access); unknown facility bed counts are excluded. '
        'The 1-bed floor stabilizes origin/destination probabilities and is '
        'a modeling assumption rather than observed utilization. Results do not '
        'establish whether clinical origin–destination travel would improve forecasting.\n')
    (OUTPUT/'06_paper_ready_text.txt').write_text(paper_panel_warning+methods+results+caveat,encoding='utf-8')
    boss=(
        ("IMPORTANT: Comparison panel differs from the manuscript, so these numbers are preliminary. " if not paper_panel_match else "") +
        "You remembered correctly — the earlier code notes a hospital-bed destination analysis. "
        "I've now tested hospital capacity as a destination weight in the actual spatial "
        "model, rather than ranking counties by their own number of beds, and compared "
        "it with both pharmacy mobility and our population–distance approach on the same "
        f"held-out county-weeks ({events} first-case events). The results were: "
        f"population–distance {fmt('DG-PCS')}; pharmacy {fmt('DG-MCS')}; "
        f"hospital capacity {fmt('DG-HCS')}. "
        "Hospital capacity is still a proxy for possible care destinations, not actual "
        "patient movements. I'd keep our main population–distance model and present "
        "the healthcare-related alternatives as exploratory sensitivities, with this "
        "limitation explicit. I also need to confirm the hospital registry's historical "
        "vintage before treating this as paper-ready evidence."
    )
    (OUTPUT/'07_boss_reply.txt').write_text(boss+'\n',encoding='utf-8')
    design=(
        f'PROJECT: {ROOT}\nPANEL: {PANEL} ({M.n} counties; {M.W} weeks)\n'
        f'PHARMACY FILE: {ph_file}\nHOSPITAL FILE: {hospital_file}\n'
        f'HOSPITAL FILE MODIFIED: {datetime.fromtimestamp(hospital_file.stat().st_mtime)}\n'
        'HIFLD facility type restriction: general acute care and critical access when TYPE field exists.\n'
        'Nonnegative known bed counts summed by county, excludes missing/negative values.\n'
        f'HCS pseudo-bed floor: {HOSPITAL_PSEUDO_BEDS:g}\n'
        f'HCS development-selected: a={a:g}; rho={rho:g} km\n'
        f'DG parameters: gamma={GAMMA}, tau={TAU}; PCS a={PCS_A}, rho={PCS_RHO_KM}\n'
        'Same risk set, case exposure and recalibration for all three models.\n'
        'Retrospective final-outcome panel, NOT timestamp-based surveillance replay.\n'
        'NO patient travel observed; hospital capacity is destination attractiveness proxy.\n'
        'Hospital file as-of-date and provenance MUST be verified before manuscript inclusion.\n'
        'Expected-manuscript panel/holdout match (2153 counties/190 events): '+ str(paper_panel_match)+'\n'+
        'Optimizer warnings: '+ ('; '.join(fail) if fail else 'none')+'\n'
        f'Runtime seconds: {time.time()-began:.1f}\n'
    )
    (OUTPUT/'08_data_and_design_notes.txt').write_text(design,encoding='utf-8')
    pd.set_option('display.width', 170)
    if paper_panel_warning:
        print('\n'+paper_panel_warning, flush=True)
    print('\n====== HEADLINE: MATCHED FORWARD HOLDOUT ======',flush=True)
    print(primary[['weeks','county_weeks','events','AUC','top10_pct','top25_pct']].round(3).to_string(),flush=True)
    print('\nPaired contrasts (forward holdout):',flush=True)
    print(ptab[ptab.design=='Forward holdout weeks 45+'][['contrast','metric','difference','lower95','upper95']].round(3).to_string(index=False),flush=True)
    print('\nHCS development selected:',hcs_choice,'\nOUTPUT:',OUTPUT,flush=True)
    print('\nIMPORTANT: confirm HIFLD data vintage before citing as prospective evidence.',flush=True)
    print('\n--- BOSS REPLY ---\n'+boss,flush=True)


if __name__=='__main__':
    main()
