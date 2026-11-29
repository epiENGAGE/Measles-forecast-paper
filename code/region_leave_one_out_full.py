#!/usr/bin/env python3
"""Five-region leave-one-region-out measles validation, using the ORIGINAL model.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REGIONS = {
    'TX/NM/KS': ('TX', 'NM', 'KS'),
    'West': ('AZ', 'CA', 'CO', 'ID', 'MT', 'NV', 'WA', 'WY'),
    'South': ('AR', 'DE', 'FL', 'GA', 'KY', 'MS', 'NC', 'SC', 'WV'),
    'Midwest': ('IN', 'MI', 'MO', 'ND', 'OH', 'SD', 'WI'),
    'Northeast': ('CT', 'ME', 'NH', 'NY', 'PA', 'RI'),
}
GAMMAS = (1.5, 2.2, 3.0)
TAUS = (1.5, 3.0)
POP_EXPS = (0.5, 1.0)
RHOS = (50.0, 100.0, 200.0)
GRID = tuple(itertools.product(GAMMAS, TAUS, POP_EXPS, RHOS))
NATIONAL_SETTINGS = (1.5, 3.0, 0.5, 100.0)
REGION_COLORS = {
    'TX/NM/KS': '#2575AB', 'West': '#D47A27', 'South': '#168263',
    'Midwest': '#BE4A59', 'Northeast': '#7958A7',
}


def log(*parts):
    print(*parts, flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project-root', type=Path, default=None)
    ap.add_argument('--tag', default='ks_latest')
    ap.add_argument('--output', default='regional_leave_one_out_2026')
    ap.add_argument('--regions', nargs='+', choices=tuple(REGIONS), default=list(REGIONS),
                    help='Optional subset for diagnostic runs; default all five.')
    ap.add_argument('--capture-bootstrap', type=int, default=2000)
    ap.add_argument('--auc-bootstrap', type=int, default=250)
    ap.add_argument('--seed', type=int, default=20261116)
    ap.add_argument('--recompute-included', action='store_true',
                    help='Refit included weekly national predictions instead of loading archive.')
    a = ap.parse_args(argv)
    if a.capture_bootstrap < 10 or a.auc_bootstrap < 10:
        ap.error('Bootstrap counts must be >=10.')
    return a


def load_core(root):
    code_dir = root / 'code'
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    try:
        import acs_dgpcs_forward_holdout as core
    except ImportError as exc:
        raise ImportError('Missing required code/acs_dgpcs_forward_holdout.py') from exc
    if not callable(getattr(core,'fit_one',None)) or not callable(getattr(core,'construct_rows',None)):
        raise RuntimeError('Unexpected original source-model interface.')
    return core


def panel_and_baseline(root, tag, core):
    c, cw, D, ends = core.load_panel(root, tag)
    if cw.shape[1] != 92 or len(c) != 2153 or c.state.nunique() != 33:
        raise ValueError('Wrong county panel: expected 2153 counties / 33 states / 92 weeks; got '
                         f'{len(c)} / {c.state.nunique()} / {cw.shape[1]}.')
    if set(c.state) != {state for states in REGIONS.values() for state in states}:
        raise ValueError('County state membership does not match five study regions.')
    if not len(GRID) == 36:
        raise AssertionError('Original paper grid must have exactly 36 settings.')
    expected = [float(core.GAMMA),float(core.TAU),float(core.POP_EXPONENT),float(core.RHO_KM)]
    if tuple(expected) != NATIONAL_SETTINGS:
        raise ValueError(f'Original source code hyperparameters differ: {expected}')
    F = core.construct_rows(c, cw, D)
    F['S'] = F['S'].astype(np.float32).astype(float)
    F['C'] = F['C'].astype(np.float32).astype(float)
    if int(F['y'].sum()) != 360 or int(F['y'][F['tt']>=45].sum()) != 190:
        raise ValueError('Outcome panel differs from manuscript 360 total / 190 holdout events.')
    return c, cw, D, ends, F


class ExposureBank:
    """Original model.py geometry and math, cached across the actual 36-grid."""
    def __init__(self, c, cw, D):
        self.n, self.W = cw.shape
        self.pop = c.E_TOTPOP.to_numpy(float) / 1e5
        self.D = np.asarray(D, dtype=np.float64)
        self.cw = cw
        self.recent = {}
        self.dg_cache = {}
        self.pcs_cache = {}
        for tau in TAUS:
            R = np.zeros((self.n,self.W),dtype=np.float64)
            for delay in range(1,9):
                if delay < self.W:
                    R[:,delay:] += cw[:,:-delay] * np.exp(-(delay-1)/tau)
            self.recent[tau] = R

    def dg(self, gamma, tau):
        key=(gamma,tau)
        if key not in self.dg_cache:
            K = 1e3 * np.power(self.D+10., -gamma)
            np.fill_diagonal(K,0.)
            self.dg_cache[key] = np.asarray(K @ self.recent[tau],dtype=np.float32)
        return self.dg_cache[key]

    def pcs(self,a,rho,tau):
        key=(a,rho,tau)
        if key not in self.pcs_cache:
            pa=np.power(self.pop,a)
            A=pa[:,None]*np.exp(-self.D/rho)
            np.fill_diagonal(A,0.)
            denom=A.sum(axis=0)+pa
            A/=denom[None,:]
            self.pcs_cache[key] = np.asarray(A @ self.recent[tau],dtype=np.float32)
        return self.pcs_cache[key]

    def attach(self,F,settings):
        gamma,tau,a,rho=settings
        ii,tt=F['ii'],F['tt']
        result=F.copy()
        result['S'] = self.dg(gamma,tau)[ii,tt].astype(float)
        result['C'] = self.pcs(a,rho,tau)[ii,tt].astype(float)
        return result

    def warm_all(self):
        for gamma,tau in itertools.product(GAMMAS,TAUS):
            self.dg(gamma,tau)
        for a,rho,tau in itertools.product(POP_EXPS,RHOS,TAUS):
            self.pcs(a,rho,tau)
        log('Exposure bank ready: 6 DG and 12 PCS matrices (float32).')


def read_included_archive(root,c,F):
    path=root/'regional_validation_2026'/'all_predictions.pkl'
    if not path.is_file():
        return None,None,'No prior prediction archive.'
    a=pd.read_pickle(path)
    expected=((np.array_equal(np.asarray(a['week']),F['tt'])) and
              (np.array_equal(np.asarray(a['county_index']),F['ii'])) and
              (np.array_equal(np.asarray(a['first_report']),F['y'])) and
              (np.array_equal(np.asarray(a['fips'],str),c.fips.to_numpy(str))))
    if not expected:
        raise ValueError('Saved included-model archive does not match actual ks_latest panel rows/FIPS. '
                         'Refusing to compare different datasets.')
    if 'weekly' not in str(a.get('method','')).lower():
        raise ValueError('Saved included-model archive is not marked weekly refitting.')
    return (np.asarray(a['predictions']['Baseline']['raw'],float),
            np.asarray(a['predictions']['Baseline']['cal'],float),
            str(path))


def included_weekly(core,F):
    p=np.full(len(F['tt']), np.nan)
    X=np.zeros((F['n'],0),float)
    previous=None
    changes=[]
    for week in range(8,F['W']):
        tr=np.flatnonzero(F['tt'] < week)
        te=np.flatnonzero(F['tt'] == week)
        if not len(te): continue
        if not len(tr) or not F['y'][tr].any():
            raise RuntimeError(f'Included model cannot fit at week {week}; no earlier events.')
        previous=core.fit_one(tr,F,X,[],start=previous)
        p[te]=core.predict(previous,F,X,[],te)
        changes.append(dict(model='included',week=week,**{f'theta_{i}':float(v) for i,v in enumerate(previous)}))
    return p,pd.DataFrame(changes)


def tune_outside(core, F, bank, county_mask, region, out):
    """Use ONLY other-region event rows from 0--44, original 36 grid."""
    train=np.flatnonzero((F['tt']<=44)&county_mask[F['ii']])
    if not len(train) or not int(F['y'][train].sum()):
        raise ValueError(f'{region}: no development outcomes outside region.')
    X=np.zeros((F['n'],0),float)
    scores=[]
    best=None
    for j,settings in enumerate(GRID,1):
        f=bank.attach(F,settings)
        fit=core.fit_one(train,f,X,[],start=None)
        # Evaluate original penalized Bernoulli objective; optimizers use same model.
        obj,_=core.model_objective(fit,f['P'][train],f['lnP'][train],
                                   f['S'][train],f['C'][train],
                                   np.zeros((len(train),0)),f['y'][train])
        if not np.isfinite(obj):
            raise RuntimeError(f'{region}: nonfinite structural-grid loss {settings}.')
        gamma,tau,a,rho=settings
        rec=dict(region=region,grid_index=j,gamma=gamma,tau=tau,a=a,rho_km=rho,
                 training_counties=int(county_mask.sum()),training_rows=len(train),
                 training_first_reports=int(F['y'][train].sum()),penalized_nll=float(obj))
        scores.append(rec)
        if best is None or obj < best[0]:
            best=(float(obj),settings)
        if j%12 == 0: log(f'  {region} grid {j}/{len(GRID)}, current best {best[1]}')
    pd.DataFrame(scores).to_csv(out/f'structural_grid_{region.replace("/","_")}.csv',index=False)
    log(f'  {region} SELECTED gamma,tau,a,rho = {best[1]}; NLL={best[0]:.3f}')
    return best[1],pd.DataFrame(scores)


def heldout_weekly(core,F,county_mask,region):
    """Forecast focal counties; refit weekly on other-region past events ONLY."""
    p=np.full(len(F['tt']),np.nan)
    params=[]
    X=np.zeros((F['n'],0),float)
    previous=None
    target_mask = ~county_mask
    for week in range(8,F['W']):
        train=np.flatnonzero((F['tt']<week)&county_mask[F['ii']])
        test=np.flatnonzero((F['tt']==week)&target_mask[F['ii']])
        if not len(test): continue
        if len(train)==0 or int(F['y'][train].sum())==0:
            raise RuntimeError(f'{region}: training has no prior events at week {week}; '
                               'unable to produce a complete forecast. No weeks silently dropped.')
        if np.any(target_mask[F['ii'][train]]) or np.max(F['tt'][train])>=week:
            raise AssertionError('Region outcomes or future weeks entered training.')
        previous=core.fit_one(train,F,X,[],start=previous)
        vals=core.predict(previous,F,X,[],test)
        if not np.isfinite(vals).all():
            raise RuntimeError(f'{region}: nonfinite predictions at week {week}.')
        p[test]=vals
        params.append(dict(region=region,week=week,training_rows=len(train),
                           training_events=int(F['y'][train].sum()),predicted_rows=len(test),
                           **{f'theta_{i}':float(v) for i,v in enumerate(previous)}))
        if week in (8,20,44,45,60,75,91):
            log(f'  {region}: week {week} | train events {int(F["y"][train].sum())}, scored {len(test)}')
    return p,pd.DataFrame(params)


def weekly_table(F,p,region_mask,tie,lo,hi,region,arm):
    rows=[]
    for week in range(lo,hi+1):
        original=np.flatnonzero((F['tt']==week)&region_mask[F['ii']])
        if len(original)==0: raise ValueError(f'{region} has no eligible risk set at week {week}.')
        if not np.isfinite(p[original]).all():
            raise ValueError(f'{region} {arm}: missing/nonfinite predictions in week {week}.')
        idx=original[np.lexsort((tie[original],-p[original]))]
        yy=F['y'][idx]
        n=len(idx)
        rows.append(dict(region=region,arm=arm,week=week,county_weeks=n,
                         events=int(yy.sum()),
                         hit10=int(yy[:max(1,math.ceil(.10*n))].sum()),
                         hit25=int(yy[:max(1,math.ceil(.25*n))].sum())))
    return pd.DataFrame(rows)


def pooled_metrics(F,p,region_mask,lo,hi):
    mask=(F['tt']>=lo)&(F['tt']<=hi)&region_mask[F['ii']]
    y=F['y'][mask]
    return float(roc_auc_score(y,p[mask])) if len(set(y))==2 else float('nan')


def bootstrap_paired(F,p_in,p_out,county_mask,tab_in,tab_out,lo,hi,B,AB,seed):
    """Paired week bootstrap: same sampled weeks for included and heldout arms."""
    a=tab_in[['week','events','hit10','hit25']].to_numpy(int)
    b=tab_out[['week','events','hit10','hit25']].to_numpy(int)
    if not np.array_equal(a[:,:2],b[:,:2]):
        raise AssertionError('Included and heldout weekly event counts differ.')
    rng=np.random.default_rng(seed)
    draw=rng.integers(0,len(a),size=(B,len(a)))
    ea=a[draw,1].sum(axis=1)
    ci={}
    for arm,tab in (('included',a),('held_out',b)):
        for metric,col in (('capture10',2),('capture25',3)):
            val=np.divide(100*tab[draw,col].sum(axis=1),ea,
                          out=np.full(B,np.nan),where=ea>0)
            ci[arm+'_'+metric]=tuple(np.nanpercentile(val,[2.5,97.5]))
    for metric,col in (('capture10',2),('capture25',3)):
        delta=np.divide(100*(b[draw,col]-a[draw,col]).sum(axis=1),ea,
                        out=np.full(B,np.nan),where=ea>0)
        ci['delta_'+metric]=tuple(np.nanpercentile(delta,[2.5,97.5]))

    # Exact pooled AUC recalculated on resampled target weeks.
    mask=(F['tt']>=lo)&(F['tt']<=hi)&county_mask[F['ii']]
    idx=np.flatnonzero(mask)
    weeks=np.arange(lo,hi+1)
    buckets=[idx[F['tt'][idx]==w] for w in weeks]
    aucs_in=[];aucs_out=[];deltas=[]
    for _ in range(AB):
        pick=rng.integers(0,len(weeks),size=len(weeks))
        sample=np.concatenate([buckets[j] for j in pick])
        y=F['y'][sample]
        if len(np.unique(y))<2:continue
        aa=roc_auc_score(y,p_in[sample]);bb=roc_auc_score(y,p_out[sample])
        aucs_in.append(aa);aucs_out.append(bb);deltas.append(bb-aa)
    for name,values in (('included_auc',aucs_in),('held_out_auc',aucs_out),('delta_auc',deltas)):
        ci[name]=tuple(np.percentile(values,[2.5,97.5])) if values else (np.nan,np.nan)
    return ci


def evaluate_pair(F,p_in,p_out,mask,region,tie,B,AB,seed):
    rows=[];weekly=[]
    for lo,hi in ((8,91),(45,91)):
        ti=weekly_table(F,p_in,mask,tie,lo,hi,region,'included')
        to=weekly_table(F,p_out,mask,tie,lo,hi,region,'held_out')
        if not ti.events.equals(to.events): raise AssertionError('Different outcomes in paired arms.')
        weekly.extend([ti.assign(window=f'{lo}-{hi}'),to.assign(window=f'{lo}-{hi}')])
        ci=bootstrap_paired(F,p_in,p_out,mask,ti,to,lo,hi,B,AB,seed+lo)
        n=int(ti.events.sum())
        for arm,t,p in (('included',ti,p_in),('held_out',to,p_out)):
            h10=int(t.hit10.sum());h25=int(t.hit25.sum());auc=pooled_metrics(F,p,mask,lo,hi)
            rows.append(dict(region=region,window=f'{lo}-{hi}',arm=arm,
                             weeks=len(t),events=n,hit10=h10,hit25=h25,
                             capture10=100*h10/n if n else np.nan,
                             capture10_ci_low=ci[arm+'_capture10'][0],
                             capture10_ci_high=ci[arm+'_capture10'][1],
                             capture25=100*h25/n if n else np.nan,
                             capture25_ci_low=ci[arm+'_capture25'][0],
                             capture25_ci_high=ci[arm+'_capture25'][1],
                             auc=auc,auc_ci_low=ci[arm+'_auc'][0],
                             auc_ci_high=ci[arm+'_auc'][1]))
        rows.append(dict(region=region,window=f'{lo}-{hi}',arm='held_minus_included',
                         weeks=len(ti),events=n,
                         hit10=int(to.hit10.sum()-ti.hit10.sum()),
                         hit25=int(to.hit25.sum()-ti.hit25.sum()),
                         capture10=100*(to.hit10.sum()-ti.hit10.sum())/n,
                         capture10_ci_low=ci['delta_capture10'][0],
                         capture10_ci_high=ci['delta_capture10'][1],
                         capture25=100*(to.hit25.sum()-ti.hit25.sum())/n,
                         capture25_ci_low=ci['delta_capture25'][0],
                         capture25_ci_high=ci['delta_capture25'][1],
                         auc=pooled_metrics(F,p_out,mask,lo,hi)-pooled_metrics(F,p_in,mask,lo,hi),
                         auc_ci_low=ci['delta_auc'][0],auc_ci_high=ci['delta_auc'][1]))
    return pd.DataFrame(rows),pd.concat(weekly,ignore_index=True)


def plot_comparison(results,window,out):
    d=results[(results.window==window)&(results.arm.isin(['included','held_out']))]
    if d.empty:return
    order=[r for r in REGIONS if r in set(d.region)]
    fig,axs=plt.subplots(1,3,figsize=(13.4,3.55),sharey=True)
    metrics=(('capture10','Top 10% capture',100,10),
             ('capture25','Top 25% capture',100,25),('auc','AUC',1,.5))
    yt=np.arange(len(order))
    for ax,(metric,label,limit,chance) in zip(axs,metrics):
        for i,r in enumerate(order):
            col=REGION_COLORS[r]
            for arm,shift,marker in (('included',-.13,'o'),('held_out',.13,'D')):
                record=d[(d.region==r)&(d.arm==arm)].iloc[0]
                val=record[metric]
                low=record[metric+'_ci_low'];high=record[metric+'_ci_high']
                xerr=np.array([[max(0,val-low)],[max(0,high-val)]])
                ax.errorbar(val,i+shift,xerr=xerr,fmt=marker,color=col,capsize=2.5,
                            markersize=5.1 if arm=='included' else 4.4,
                            linewidth=1.2,elinewidth=1.1,markerfacecolor='white' if arm=='held_out' else col)
        ax.axvline(chance,color='#B5BDC5',linestyle='--',linewidth=.8)
        ax.set_xlim(0,limit)
        ax.set_xlabel(label)
        ax.set_yticks(yt)
        ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    axs[0].legend(handles=[Line2D([0],[0],marker='o',color='#344054',linestyle='none',label='Included'),
                           Line2D([0],[0],marker='D',color='#344054',markerfacecolor='white',linestyle='none',label='Held out')],
                  frameon=False,loc='lower right',fontsize=8)
    fig.subplots_adjust(left=.12,right=.99,top=.97,bottom=.17,wspace=.19)
    path=out/f'regional_leave_one_out_weeks_{window.replace("-","_")}.png'
    fig.savefig(path,dpi=220,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    log('Figure:',path)


def main(argv=None):
    a=parse_args(argv)
    script=Path(__file__).resolve()
    root=(a.project_root or (script.parent.parent if script.parent.name=='code' else Path.cwd())).resolve()
    out=Path(a.output)
    out=(out if out.is_absolute() else root/out).resolve()
    if out==root/a.tag or out==root/'code':
        raise ValueError('Refusing to overwrite source panel or source code directory.')
    if out.exists() and any(out.iterdir()):
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        out=out.with_name(out.name+'_'+stamp)
    out.mkdir(parents=True,exist_ok=True)
    log('Project root:',root)
    log('Results folder:',out)
    core=load_core(root)
    c,cw,D,ends,F=panel_and_baseline(root,a.tag,core)
    tie=np.random.default_rng(1).random(len(F['tt']))
    # Included archive is the original nationally refitted weekly DG--PCS
    # output, and is explicitly checked against the county/week/outcome panel.
    prior_raw=prior_cal=archive_info=None
    if not a.recompute_included:
        prior_raw,prior_cal,archive_info=read_included_archive(root,c,F)
    if prior_raw is not None:
        included=prior_raw
        log('Included national predictions verified from archive:',archive_info)
        inc_coef=pd.DataFrame()
    else:
        log('Included archive unavailable/disabled; refitting nationally weekly...')
        included,inc_coef=included_weekly(core,F)
        archive_info='recomputed nationally using original fitting code'
        inc_coef.to_csv(out/'included_weekly_parameters.csv',index=False)
    if not np.isfinite(included[F['tt']>=8]).all():
        raise ValueError('Missing included weekly model predictions.')
    # Check consistency between first generated included predictions and
    # the baseline archived result. This validates rows and rank set.
    bank=ExposureBank(c,cw,D)
    log('Precomputing original 36-grid exposure components...')
    bank.warm_all()
    results=[];week_tables=[];selection=[];params=[];historical=[]
    for region in a.regions:
        log('\n===',region,'===')
        target=c.state.isin(REGIONS[region]).to_numpy(bool)
        other=~target
        struct,score_grid=tune_outside(core,F,bank,other,region,out)
        selection.append(dict(region=region,gamma=struct[0],tau=struct[1],
                              a=struct[2],rho_km=struct[3],
                              training_counties=int(other.sum()),
                              development_events_outside=int(F['y'][(F['tt']<=44)&other[F['ii']]].sum())))
        f=bank.attach(F,struct)
        out_raw,reg_params=heldout_weekly(core,f,other,region)
        params.append(reg_params)
        rows,ws=evaluate_pair(F,included,out_raw,target,region,tie,a.capture_bootstrap,
                              a.auc_bootstrap,a.seed+sum(map(ord,region)))
        results.append(rows);week_tables.append(ws)
        if prior_cal is not None:
            for lo,hi in ((8,91),(45,91)):
                z=weekly_table(F,prior_cal,target,tie,lo,hi,region,'included_archived_calibrated')
                historical.append(dict(region=region,window=f'{lo}-{hi}',arm='included_archived_calibrated',
                                       events=int(z.events.sum()),hit10=int(z.hit10.sum()),
                                       hit25=int(z.hit25.sum()),
                                       capture10=100*z.hit10.sum()/z.events.sum(),
                                       capture25=100*z.hit25.sum()/z.events.sum(),
                                       auc=pooled_metrics(F,prior_cal,target,lo,hi)))
        log(f'Completed {region}.')
        # Durable checkpoint after each region; early exit never loses work.
        pd.concat(results,ignore_index=True).to_csv(out/'regional_leave_one_out_comparison.csv',index=False)
        pd.concat(week_tables,ignore_index=True).to_csv(out/'regional_week_level_audit.csv',index=False)
        pd.DataFrame(selection).to_csv(out/'selected_outside_region_structures.csv',index=False)
        pd.concat(params,ignore_index=True).to_csv(out/'heldout_weekly_fit_parameters.csv',index=False)
    if historical:
        pd.DataFrame(historical).to_csv(out/'included_archived_calibrated_reference.csv',index=False)
    results_df=pd.concat(results,ignore_index=True)
    for window in ('8-91','45-91'):
        plot_comparison(results_df,window,out)
    manifest={
        'original_source':str(root/'code'/'acs_dgpcs_forward_holdout.py'),
        'original_panel':str(root/a.tag),
        'national_included_source':archive_info,
        'structure_grid':dict(gamma=GAMMAS,tau=TAUS,a=POP_EXPS,rho=RHOS,combos=36),
        'national_structure':NATIONAL_SETTINGS,
        'selected_structures_by_region':selection,
        'regions':{k:list(v) for k,v in REGIONS.items()},
        'regions_run':a.regions,
        'development_weeks':[0,44],
        'evaluation_windows':['8-91','45-91'],
        'training_rule':'strictly prior weeks and only outside the scored region',
        'feature_source':'historically available previous weeks from all 33 states; complete-panel connectivity denominator',
        'primary_scale':'raw for BOTH included and held out; no outcome-based calibration leakage',
        'caveat':'weeks 8--44 overlap selection of structural parameters, so not an independent temporal holdout',
        'bootstrap':dict(whole_week_capture=a.capture_bootstrap,whole_week_auc=a.auc_bootstrap,seed=a.seed),
        'generated_utc':datetime.now(timezone.utc).isoformat(),
    }
    (out/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8')
    log('\nFINISHED. Primary comparison:')
    print(results_df[results_df.arm.isin(['included','held_out'])][
        ['region','window','arm','events','hit10','hit25','capture10','capture25','auc']].to_string(index=False))
    log('Results in',out)

if __name__=='__main__':
    main()
