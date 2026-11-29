#!/usr/bin/env python3
"""Select representative weeks and plot a two-panel revised measles Figure 1.

Scientific source: uploaded code folder's model.py/run.py (DG--PCS = V2)
and figure2_measles_maps_publication.py (county mapping geometry).

Panel A uses the *separately fitted* TX/NM/KS forecast: results['res']['focal'].
Panel B uses pooled 33-state forecasts: results['res']['pooled'].
Both score the same retrospective county-week outcome, with week-specific
rankings over their CORRECT, distinct model risk sets. It does not crop a
nationally ranked forecast and call it a regional model.

The file code(5).zip contains scripts but no saved models, case data, or county
geography. Put THIS SCRIPT inside your existing MeaslesUS/code/ directory,
where figure2_measles_maps_publication.py already lives, then run:

    python code/figure1_representative_maps.py --project-root .

Prerequisites in project root:
    ks_latest/c.pkl, ks_latest/cw.npy, ks_latest/ends.pkl,
    ks_latest/results.pkl (must include focal and pooled, from run.py full),
    geojson-counties-fips.json (or resfig/geojson-counties-fips.json)

Alternative latest saved predictions:
    --results-file results_plus.pkl  # from run_plus.py ks_latest full

Outputs: publication PDF/SVG/PNG, candidate and selection CSV audit,
caption in plain text and LaTeX. No refitting, no hard-coded event counts.

If geometry is not on disk, the imported original map helper can download it
from Plotly/Census; an internet connection may therefore be needed ONCE.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch
from matplotlib.lines import Line2D
from matplotlib.collections import PatchCollection, LineCollection
import numpy as np
import pandas as pd

TOP10 = '#E79B31'        # orange
NEXT15 = '#F8D4A0'       # light orange: >10% and <=25%
PRIOR = '#87939C'        # previously reported
OTHER = '#FFFFFF'        # still at risk, unselected
OUTSIDE = '#E7EAED'      # outside this panel's model
BLUE = '#174F8A'         # top-10% first report: star
TEAL = '#00838B'         # 10-25% first report: diamond
BLACK = '#1F2933'        # outside top-25% first report: X
BORDER = '#CBD1D5'
REGION_CODES = {'48', '35', '20'}  # TX / NM / KS (as in model.py FOCAL)
START = 8
HOLDOUT = 45


def geofuncs():
    """Reuse the geometry/projection from the user's actual mapping script."""
    import figure2_measles_maps_publication as geo
    return geo


def fips_array(values):
    return pd.Series(values).astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(5).to_numpy()


def get_saved_paths(project: Path, tag: str, results_filename: str):
    options = [project / tag, project / 'final' / tag]
    expected = ('c.pkl', 'cw.npy', 'ends.pkl', results_filename)
    data = next((p for p in options if all((p / x).is_file() for x in expected)), None)
    if data is None:
        errors = '\n'.join('  ' + str(p / x) for p in options for x in expected
                           if not (p / x).is_file())
        raise FileNotFoundError(
            'Saved forecast outputs are missing. The code ZIP only contained Python scripts.\n'
            f'Searched:\n{errors}\n'
            'To generate ORIGINAL results.pkl with distinct regional and pooled predictions,\n'
            'run from your full project (not this ZIP): python code/run.py ks_latest full\n'
            'Do not substitute a pooled forecast cropped to TX/NM/KS for the regional fit.'
        )
    return data


def load_predictions(data: Path, fname: str, variant: str, calibration: str):
    c = pd.read_pickle(data / 'c.pkl')
    saved = pd.read_pickle(data / fname)
    cw = np.load(data / 'cw.npy', allow_pickle=False)
    ends = pd.to_datetime(pd.read_pickle(data / 'ends.pkl'))
    fips = fips_array(c['fips'])
    assert len(fips) == len(set(fips)), 'County FIPS are duplicated.'
    if cw.ndim != 2 or cw.shape[0] != len(c) or len(ends) != cw.shape[1]:
        raise ValueError('c.pkl, cw.npy, and ends.pkl have inconsistent dimensions.')

    if 'res' not in saved or 'focal' not in saved['res'] or 'pooled' not in saved['res']:
        raise ValueError(
            'Saved results must contain both res["focal"] and res["pooled"].\n'
            'Rerun original code/run.py ks_latest full (or run_plus.py ks_latest full).'
        )
    arr = {}
    for scope in ('focal', 'pooled'):
        try:
            arr[scope] = np.asarray(saved['res'][scope][calibration][variant], dtype=float)
        except KeyError as e:
            raise ValueError(f'Missing {scope}/{calibration}/{variant} forecast: {e}') from e
    nrows = len(saved['tt'])
    for key in ('ii','y','lab','reg'):
        if len(saved[key]) != nrows:
            raise ValueError(f'Saved results row column {key} length mismatch.')
    if any(len(x) != nrows for x in arr.values()):
        raise ValueError('Saved prediction vectors do not align with county-week rows.')
    if 'rnd' in saved and len(saved['rnd']) == nrows:
        rnd = np.asarray(saved['rnd'], dtype=float)
    else:
        rnd = np.random.default_rng(1).random(nrows)
    if not np.isfinite(rnd).all():
        raise ValueError('Nonfinite tie-breaking random values.')
    tt = np.asarray(saved['tt'], dtype=int)
    ii = np.asarray(saved['ii'], dtype=int)
    y = np.asarray(saved['y'], dtype=float)
    lab = np.asarray(saved['lab'], dtype=bool)
    reg = np.asarray(saved['reg'], dtype=bool)
    if (ii.min() < 0 or ii.max() >= len(c) or tt.min() < 0):
        raise ValueError('Invalid county/week indices in results.')
    is_focal = np.array([f[:2] in REGION_CODES for f in fips])
    if not np.array_equal(reg, is_focal[ii]):
        raise ValueError('Saved regional mask is NOT TX/NM/KS; inspect FOCAL settings.')
    if not np.isin(y[lab], [0,1]).all():
        raise ValueError('Saved observed outcomes must be binary first-report indicators.')
    # Critical alignment audit: county-week labels must agree with cases used to draw maps.
    first = np.where((cw > 0).any(1), np.argmax(cw > 0, 1), -1)
    check = lab & (tt < cw.shape[1])
    if not np.array_equal(y[check].astype(int), (first[ii[check]] == tt[check]).astype(int)):
        raise ValueError('Outcome labels do not match cw.npy. Do NOT plot mixed model/dataset versions.')
    if {'INTPTLONG', 'INTPTLAT'} - set(c.columns):
        raise ValueError('County metadata must contain INTPTLONG and INTPTLAT for dispersion audit.')
    lon = pd.to_numeric(c['INTPTLONG'], errors='coerce').to_numpy()
    lat = pd.to_numeric(c['INTPTLAT'], errors='coerce').to_numpy()
    if not np.isfinite(lon).all() or not np.isfinite(lat).all():
        raise ValueError('Missing county interior coordinates. Refuse to guess event dispersion.')
    return dict(c=c, cw=cw, ends=ends, fips=fips, tt=tt, ii=ii, y=y, lab=lab,
                reg=reg, scores=arr, rnd=rnd, first=first, lon=lon, lat=lat)


def dispersion_km(lon, lat):
    """Median pairwise great-circle separation among reported-event counties."""
    if len(lon) < 2:
        return 0.0
    a, b = np.deg2rad(np.asarray(lat)), np.deg2rad(np.asarray(lon))
    dphi = a[:,None] - a[None,:]
    dlam = b[:,None] - b[None,:]
    h = np.sin(dphi/2)**2 + np.cos(a[:,None])*np.cos(a[None,:])*np.sin(dlam/2)**2
    vals = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    return float(np.median(vals[np.triu_indices(len(a), k=1)]))


def rank_one_week(data, scope, w):
    mask = data['lab'] & (data['tt']==w) & (data['reg'] if scope=='focal' else True)
    score = data['scores'][scope]
    mask &= np.isfinite(score)
    rr = np.flatnonzero(mask)
    if len(rr)==0:
        return None
    ci = data['ii'][rr]
    if len(set(ci)) != len(ci):
        raise ValueError(f'{scope} week {w}: duplicate county rows (check snapshots and results).')
    # Ties: saved model's fixed-seed random numbers, consistent with model.weekstats.
    order = np.lexsort((data['rnd'][rr], -score[rr]))
    k10 = max(1, int(np.ceil(.10 * len(rr))))
    k25 = max(1, int(np.ceil(.25 * len(rr))))
    inds10 = ci[order[:k10]]
    inds25 = ci[order[:k25]]
    event_inds = ci[data['y'][rr] == 1]
    ev = set(event_inds.tolist())
    hit10 = len(ev.intersection(inds10))
    hit25 = len(ev.intersection(inds25))
    disp = dispersion_km(data['lon'][event_inds], data['lat'][event_inds])
    return dict(scope=scope, week=int(w), date=str(pd.Timestamp(data['ends'][w]).date()),
                nrisk=len(rr), events=len(ev), n10=k10, n25=k25,
                hit10=hit10, hit25=hit25,
                p10=hit10/len(ev) if ev else np.nan,
                p25=hit25/len(ev) if ev else np.nan,
                dispersion_km=disp,
                n_event_states=len({data['fips'][i][:2] for i in ev}),
                top10=set(data['fips'][inds10]),
                band10_25=set(data['fips'][inds25])-set(data['fips'][inds10]),
                event_fips=set(data['fips'][event_inds]),
                at_risk=set(data['fips'][ci]),
               )


def candidates(data, scope, period):
    W = len(data['ends'])
    start = HOLDOUT if period == 'holdout' else START
    rows = [rank_one_week(data, scope, w) for w in range(start, W)]
    return [r for r in rows if r is not None]


def score_candidates(rows, min_events, min_dispersion, max_deviation):
    """Pooled event-weighted baseline; selection prioritizes typicality, not best-case hits."""
    if not rows:
        raise ValueError('No scored forecast weeks in the requested evaluation period.')
    event_total = sum(r['events'] for r in rows)
    if event_total <= 0:
        raise ValueError('No first-report events in evaluation period.')
    pooled10 = sum(r['hit10'] for r in rows)/event_total
    pooled25 = sum(r['hit25'] for r in rows)/event_total
    finite = [r for r in rows if r['events'] >= min_events]
    for r in rows:
        r['pooled10'] = pooled10
        r['pooled25'] = pooled25
        if r['events']:
            r['delta10_pp'] = 100*(r['p10']-pooled10)
            r['delta25_pp'] = 100*(r['p25']-pooled25)
            # Both thresholds count equally; no reward for unusually high capture.
            r['typicality_error_pp'] = abs(r['delta10_pp'])+abs(r['delta25_pp'])
        else:
            r['delta10_pp'] = r['delta25_pp'] = np.nan
            r['typicality_error_pp'] = np.nan
        r['passes_event_minimum'] = r['events'] >= min_events
        r['passes_dispersion'] = r['dispersion_km'] >= min_dispersion
        r['passes_near_average'] = (r['events']>0 and
                                    abs(r['delta10_pp']) <= max_deviation and
                                    abs(r['delta25_pp']) <= max_deviation)
        r['eligible'] = (r['passes_event_minimum'] and r['passes_dispersion'] and
                         r['passes_near_average'])
    if not finite:
        raise ValueError(f'No week has >= {min_events} observed first reports. '
                         'Do not mislabel a different week as satisfying this criterion.')
    good = [r for r in rows if r['eligible']]
    # A strict match is preferred; no silent relaxation of boss's criteria.
    if not good:
        best = sorted(finite, key=lambda r:(r['typicality_error_pp'], -r['dispersion_km']))[:5]
        desc = '\n'.join(f"  week {r['week']} ({r['date']}): {r['events']} events, "
                         f"top10={r['p10']:.1%}, top25={r['p25']:.1%}, "
                         f"dispersion={r['dispersion_km']:.0f}km" for r in best)
        raise ValueError('No eligible week meets ALL thresholds (min events, dispersion, '
                         'and closeness to pooled mean). Candidate CSV was written.\n'
                         'Closest high-event weeks:\n'+desc+'\n'
                         'If scientifically defensible, adjust the explicit CLI thresholds; '
                         'the script will record the choice.')
    chosen = sorted(good, key=lambda r:(r['typicality_error_pp'], -r['dispersion_km'], -r['events'], r['week']))[0]
    return chosen, pooled10, pooled25


def safe_audit(rows):
    keep = ('scope','week','date','nrisk','events','n10','n25','hit10','hit25','p10','p25',
            'pooled10','pooled25','delta10_pp','delta25_pp','typicality_error_pp',
            'dispersion_km','n_event_states','passes_event_minimum','passes_dispersion',
            'passes_near_average','eligible')
    return pd.DataFrame([{k:r.get(k,np.nan) for k in keep} for r in rows])


def make_map(ax, panel, county_geometries, data, geo):
    extent = panel['extent']
    allowed = (set(f for f in data['fips'] if f[:2] in REGION_CODES)
               if panel['scope']=='focal' else set(data['fips']))
    all_prior = allowed - panel['at_risk']
    if (panel['top10'] & panel['band10_25'] or
        not panel['top10'] <= panel['at_risk'] or
        not panel['band10_25'] <= panel['at_risk'] or
        not panel['event_fips'] <= panel['at_risk']):
        raise ValueError('Invalid risk sets: colored and event counties must be eligible.')
    paths, colors = [], []
    for fips, geom in county_geometries.items():
        if fips in panel['top10']:
            color = TOP10
        elif fips in panel['band10_25']:
            color = NEXT15
        elif fips in all_prior:
            color = PRIOR
        elif fips in panel['at_risk']:
            color = OTHER
        else:
            color = OUTSIDE
        for polygon in geo.extract_polygons(geom):
            outer = np.asarray(polygon[0],dtype=float)
            if (outer[:,0].max() < extent[0] - 1 or outer[:,0].min() > extent[1] + 1
                or outer[:,1].max() < extent[2] - 1 or outer[:,1].min() > extent[3] + 1):
                continue
            path = geo.polygon_path(polygon)
            if path is not None:
                paths.append(PathPatch(path)); colors.append(color)
    ax.add_collection(PatchCollection(paths, facecolors=colors, edgecolors=BORDER,
                                     linewidths=.15, zorder=1, antialiased=True))
    outlines = geo.border_segments(county_geometries, extent)
    if outlines:
        ax.add_collection(LineCollection(outlines, colors='#596873', linewidths=.7,zorder=2))
    categories = (
        (panel['event_fips'] & panel['top10'], '*', BLUE, 125),
        (panel['event_fips'] & panel['band10_25'], 'D', TEAL, 75),
        (panel['event_fips']-panel['top10']-panel['band10_25'], 'X', BLACK, 65),
    )
    pts = {}
    for f, lo, la in zip(data['fips'], data['lon'], data['lat']):
        pts[f] = tuple(float(v) for v in geo.albers(lo, la))
    for flags, marker, color, size in categories:
        if not flags: continue
        xy = np.array([geo.internal_point(f, county_geometries[f], pts)
                       for f in sorted(flags)], dtype=float)
        ax.scatter(xy[:,0],xy[:,1], marker=marker, s=size, color=color,
                   edgecolors='white', linewidths=.9, zorder=4)
    xlim, ylim = geo.projected_limits(extent)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect('equal'); ax.axis('off')
    which = 'A' if panel['scope']=='focal' else 'B'
    ax.text(.012,.985,which,ha='left',va='top',transform=ax.transAxes,
            fontsize=13,weight='bold',color='#1f2937')


def save_visual(regional, national, data, geo, geometries, out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig, axs = plt.subplots(1,2,figsize=(14.6,6.5),gridspec_kw={'width_ratios':[1,1.47]})
    for ax,p in zip(axs,[regional,national]):
        make_map(ax,p,geometries,data,geo)
    leg = [
        Patch(facecolor=TOP10,edgecolor=BORDER,label='Highest-risk 10%'),
        Patch(facecolor=NEXT15,edgecolor=BORDER,label='Next 15% (10–25% band)'),
        Line2D([0],[0],marker='*',color='none',markerfacecolor=BLUE,
               markeredgecolor='white',markersize=12,label='First report: top 10%'),
        Line2D([0],[0],marker='D',color='none',markerfacecolor=TEAL,
               markeredgecolor='white',markersize=8,label='First report: 10–25% band'),
        Line2D([0],[0],marker='X',color='none',markerfacecolor=BLACK,
               markeredgecolor='white',markersize=8,label='First report: outside top 25%'),
        Patch(facecolor=PRIOR,edgecolor=BORDER,label='Previously reporting county'),
        Patch(facecolor=OTHER,edgecolor=BORDER,label='Other county at risk'),
        Patch(facecolor=OUTSIDE,edgecolor=BORDER,label='Outside this model'),
    ]
    fig.legend(handles=leg,loc='lower center',bbox_to_anchor=(.5,.028),
               ncol=4,frameon=False,fontsize=9,columnspacing=1.4,handlelength=1.5)
    fig.subplots_adjust(left=.012,right=.993,top=.97,bottom=.195,wspace=.045)
    for ext in ('pdf','svg','png'):
        dest = out / ('Figure1_representative_first_reports.'+ext)
        fig.savefig(dest,bbox_inches='tight',pad_inches=.10,
                    dpi=600 if ext=='png' else None)
        print('Saved',dest)
    plt.close(fig)


def add_caption(regional,national, reg_period,nat_period, args, out):
    def panel(p, name, scope, period):
        return (f'{name}: {scope} DG--PCS rolling forecast for week ending {p["date"]} '
                f'({period} evaluation). Among {p["events"]} counties reporting their first case, '
                f'{p["hit10"]} ({p["p10"]:.1%}) fell in the highest-risk 10%, and '
                f'{p["hit25"]} ({p["p25"]:.1%}) in the highest-risk 25% '
                f'(including {p["hit25"]-p["hit10"]} in the 10--25% band). '
                f'The median separation of first-report county points was '
                f'{p["dispersion_km"]:.0f} km. The event-weighted pooled rates over the '
                f'corresponding {period} forecast weeks were '
                f'{p["pooled10"]:.1%} and {p["pooled25"]:.1%}.')
    text = (
        'Figure 1. Representative weekly predictions of first county measles reports. '
        + panel(regional, '(A)', 'TX/NM/KS regional-model',reg_period) + ' '
        + panel(national, '(B)', '33-state pooled-model',nat_period) + ' '
        + 'Counties were ranked separately within each model’s week-specific at-risk set. '
        + 'Dark orange marks the highest-risk 10%, light orange the next 15% '
        + '(10–25%); blue stars show first reports in the top 10%, teal diamonds '
        + 'those in the 10–25% band, and black crosses those outside the top 25%. '
        + 'Grey counties had previously reported measles, white counties were at risk '
        + 'but not selected, and pale grey counties were outside the panel model. '
        + f'Weeks were chosen by a deterministic search requiring at least {args.min_events} '
        + 'first-report events, median pairwise event-county separation at least '
        + f'{args.regional_dispersion:g} km (A) or {args.national_dispersion:g} km (B), '
        + f'and top-10% and top-25% hit rates each within {args.near_pp:g} percentage points '
        + 'of the corresponding pooled rate; among eligible weeks, the sum of absolute '
        + 'percentage-point differences was minimized, then geographic dispersion maximized. '
        + 'Weeks were selected for representativeness, not exceptional hit rates.'
    )
    if reg_period == 'all' and regional['week'] < HOLDOUT:
        text += (' Panel A is an illustration from the regional rolling forecasts '
                 'before the post-development holdout, not an independent temporal validation.')
    (out/'Figure1_caption.txt').write_text(text+'\n',encoding='utf-8')
    (out/'Figure1_caption_latex.txt').write_text(text.replace('%', r'\%').replace('–','--')+'\n',encoding='utf-8')
    print('\n'+text)


def main():
    pa=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent.parent)
    pa.add_argument('--tag',default='ks_latest')
    pa.add_argument('--results-file',default='results.pkl',help='Saved results filename, e.g. results_plus.pkl')
    pa.add_argument('--variant',default='V2',help='DG--PCS reference model, default V2')
    pa.add_argument('--calibration',choices=('cal','raw'),default='cal')
    pa.add_argument('--regional-period',choices=('all','holdout'),default='all',
                    help='Regional: all scored rolling weeks (default) or holdout weeks 45+ only')
    pa.add_argument('--national-period',choices=('all','holdout'),default='holdout')
    pa.add_argument('--min-events',type=int,default=5)
    pa.add_argument('--regional-dispersion',type=float,default=120.,help='Min median pairwise km')
    pa.add_argument('--national-dispersion',type=float,default=400.,help='Min median pairwise km')
    pa.add_argument('--near-pp',type=float,default=20.,help='Max abs difference from pooled hit rate at EACH threshold, in percentage points')
    pa.add_argument('--geojson',type=Path,default=None)
    pa.add_argument('--output-dir',type=Path,default=None)
    args=pa.parse_args()
    if args.min_events < 5:
        raise ValueError('The supervisor explicitly requires at least 5 first reports; --min-events must be >= 5.')
    if args.near_pp < 0 or args.regional_dispersion < 0 or args.national_dispersion < 0:
        raise ValueError('Thresholds must be nonnegative.')
    root=args.project_root.resolve()
    data_path=get_saved_paths(root,args.tag,args.results_file)
    data=load_predictions(data_path,args.results_file,args.variant,args.calibration)
    output=(args.output_dir.resolve() if args.output_dir else root/'figures_publication')
    output.mkdir(parents=True,exist_ok=True)
    regional_rows=candidates(data,'focal',args.regional_period)
    national_rows=candidates(data,'pooled',args.national_period)
    # Write diagnostic CSV even if the thresholds yield no qualifying week.
    selections=[]
    errors=[]
    for scope, rows, disp in [('focal',regional_rows,args.regional_dispersion),
                              ('pooled',national_rows,args.national_dispersion)]:
        try:
            choice,_,_=score_candidates(rows,args.min_events,disp,args.near_pp)
            selections.append(choice)
        except ValueError as ex:
            errors.append(f'{scope}: {ex}')
        safe_audit(rows).to_csv(output/f'Figure1_{scope}_candidate_weeks.csv',index=False)
    if errors:
        raise RuntimeError('\n\n'.join(errors)+'\nCandidate-week audits were written to '+str(output))
    reg,nat=selections
    if args.national_period=='holdout' and args.variant=='V2' and args.calibration=='cal':
        ev_total=sum(r['events'] for r in national_rows)
        h10_total=sum(r['hit10'] for r in national_rows)
        h25_total=sum(r['hit25'] for r in national_rows)
        print(f'National holdout audit: {ev_total} first reports, '
              f'{h10_total} top-10% hits, {h25_total} top-25% hits.')
        if (ev_total,h10_total,h25_total)!=(190,98,148):
            print('WARNING: National holdout counts differ from the current manuscript '
                  '(190 events, 98 top-10%, 148 top-25%). Check saved run, variant, '
                  'calibration and tie-breaking before citing this figure.')
    reg['extent']=(-109.6,-92.5,25.4,40.4); nat['extent']=(-125.2,-66.3,24.2,49.8)
    safe_audit(selections).to_csv(output/'Figure1_selected_weeks.csv',index=False)
    print('Selected:\n'+safe_audit(selections).to_string(index=False))
    geo=geofuncs()
    # Reuse the original project's geometry handling, including current CT county-equivalent fixes.
    if args.geojson:
        shp=args.geojson.resolve()
    else:
        paths=[root/'resfig'/'geojson-counties-fips.json',root/'geojson-counties-fips.json',
               root/'data'/'geojson-counties-fips.json',root/'in'/'geojson-counties-fips.json']
        shp=next((p for p in paths if p.exists()),paths[0])
        if not shp.exists():
            print('No county GeoJSON found. Use original map script to download/cache geography:')
            print(f'  python code/figure2_measles_maps_publication.py {args.tag} --project-root "{root}"')
            print('Or supply --geojson /path/to/geojson-counties-fips.json')
            raise FileNotFoundError('County boundary GeoJSON missing: '+str(shp))
    county_geometries=geo.load_geography(shp,set(data['fips']))
    save_visual(reg,nat,data,geo,county_geometries,output)
    add_caption(reg,nat,args.regional_period,args.national_period,args,output)
    print('\nDone. Audit CSVs contain actual counts/pooled benchmarks for each candidate week.')

if __name__=='__main__':
    main()
