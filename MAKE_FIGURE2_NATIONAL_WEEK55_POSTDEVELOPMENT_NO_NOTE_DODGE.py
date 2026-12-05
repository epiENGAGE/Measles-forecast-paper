"""Figure 2 A/B/C with a NATIONALLY ranked map and mockup-style regional panels.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch, PathPatch
from matplotlib.lines import Line2D

# These are from the original code(8).zip; put this script beside them in /code.
import figure1_representative_maps as modelmap
import figure2_measles_maps_publication as geom

# ====================== USER OPTIONS =============================
PROJECT_ROOT = Path(r'C:\Users\nj7786\Downloads\MeaslesUS')
# If this path is not correct, the script also tries the parent of its own location.
MAP_WEEK = 55                          # Jan 23, 2026; post-development example (weeks 45--91)
X_AXIS_MODE = 'median'                # median first-report date within weeks 45--91
PREDICTION_KIND = 'cal'               # 'cal' is the original manuscript plotting convention
PANEL_B_ARM_DODGE_DAYS = 5.0           # half-distance between model arms in panel B
PANEL_B_METRIC_DODGE_DAYS = 2.5        # half-distance between capture markers in panel B
MODEL_VERSION = 'V2'                  # DG + PCS population-distance model
# =================================================================

REGIONS = ['TX/NM/KS', 'West', 'South', 'Midwest', 'Northeast']
STATES = {
    'TX/NM/KS': ('TX','NM','KS'),
    'West': ('AZ','CA','CO','ID','MT','NV','WA','WY'),
    'South': ('AR','DE','FL','GA','KY','MS','NC','SC','WV'),
    'Midwest': ('IN','MI','MO','ND','OH','SD','WI'),
    'Northeast': ('CT','ME','NH','NY','PA','RI'),
}
COLORS = {
    'TX/NM/KS': '#7652ad', 'West': '#2478bd', 'South': '#ca388c',
    'Midwest': '#258760', 'Northeast': '#b38b00',
}
ORANGE = '#EA7300'
PALE = '#FAD9A4'
GREY = '#939393'
OUTSIDE = '#E8E9E9'
BLUE = '#204A9B'
TEAL = '#11A497'
BLACK = '#15191d'
BORDER = '#b4bac0'  # darker county boundaries for print


def project_root():
    choices = [PROJECT_ROOT]
    if '__file__' in globals():
        choices.append(Path(__file__).resolve().parent.parent)
    choices += [Path.cwd(), Path.cwd().parent]
    for p in choices:
        if (p/'ks_latest'/'results.pkl').is_file() and (p/'ks_latest'/'c.pkl').is_file():
            return p
    raise FileNotFoundError('Cannot find ks_latest/results.pkl and c.pkl. Set PROJECT_ROOT at top.')


def results_csv(root):
    direct = root/'regional_leave_one_out_2026'/'regional_leave_one_out_comparison.csv'
    if direct.exists(): return direct
    matches = list(root.glob('regional_leave_one_out_2026*/regional_leave_one_out_comparison.csv'))
    if matches: return sorted(matches, key=lambda x:x.stat().st_mtime)[-1]
    raise FileNotFoundError('Cannot find regional_leave_one_out_comparison.csv')


def county_geojson(root):
    options = [root/'resfig'/'geojson-counties-fips.json',
               root/'geojson-counties-fips.json',
               root/'data'/'geojson-counties-fips.json',
               root/'in'/'geojson-counties-fips.json']
    for p in options:
        if p.exists(): return p
    raise FileNotFoundError('Missing county GeoJSON. Run your original map script to cache the county geometry.')


def plot_national_county_map(ax, data, week, county_geom):
    # Original saved pooled model scores, ranked over the WHOLE 33-state risk set.
    ranked = modelmap.rank_one_week(data, 'pooled', week)
    if ranked is None:
        raise ValueError(f'Missing pooled national forecast for week {week}')
    eligibility = ranked['at_risk']
    top10 = ranked['top10']
    band = ranked['band10_25']
    reports = ranked['event_fips']
    existing = set(data['fips'])
    previous = existing - eligibility
    if top10 & band or not (top10|band|reports).issubset(eligibility):
        raise ValueError('National forecast risk sets are inconsistent')

    extent = (-125.2,-66.3,24.2,49.8)
    shapes, colors = [], []
    for fips, shape in county_geom.items():
        if fips in top10: fill = ORANGE
        elif fips in band: fill = PALE
        elif fips in previous: fill = GREY
        elif fips in eligibility: fill = '#ffffff'
        else: fill = OUTSIDE
        for polygon in geom.extract_polygons(shape):
            outer = np.asarray(polygon[0], dtype=float)
            if outer[:,0].max() < extent[0]-1 or outer[:,0].min() > extent[1]+1 \
               or outer[:,1].max() < extent[2]-1 or outer[:,1].min() > extent[3]+1:
                continue
            path = geom.polygon_path(polygon)
            if path is not None:
                shapes.append(PathPatch(path))
                colors.append(fill)
    ax.add_collection(PatchCollection(
        shapes, facecolors=colors, edgecolors=BORDER, linewidths=0.27,
        antialiased=True, zorder=1))

    # NO regional boundaries, text or other indicators on the map.
    # Likewise no regional outlines are imported from old map images.
    model_points = {f:tuple(float(v) for v in geom.albers(lo,la))
                    for f,lo,la in zip(data['fips'],data['lon'],data['lat'])}
    for flags,marker,color,size in [(reports & top10,'*',BLUE,115),
                                     (reports & band,'D',TEAL,60),
                                     (reports-top10-band,'X',BLACK,55)]:
        if not flags: continue
        xy = np.array([geom.internal_point(f,county_geom[f],model_points)
                       for f in sorted(flags)], dtype=float)
        ax.scatter(xy[:,0],xy[:,1],marker=marker,s=size,color=color,
                   edgecolors='white',linewidths=.7,zorder=3)
    xlim,ylim = geom.projected_limits(extent)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect('equal');ax.axis('off')
    return ranked


def interval(ax, x, val, low, high, color, marker, included):
    val, low, high = float(val),float(low),float(high)
    ax.errorbar(x,val,yerr=[[max(val-low,0)],[max(high-val,0)]],
                fmt=marker,color=color,markerfacecolor=('white' if included else color),
                markeredgecolor=color,markeredgewidth=1.2,markersize=6.5,
                capsize=2.2,linewidth=1.0,elinewidth=1.0,zorder=5)


def main():
    if X_AXIS_MODE not in ('first','median'):
        raise ValueError('X_AXIS_MODE must be first or median')
    root = project_root()
    datadir = root/'ks_latest'
    data = modelmap.load_predictions(datadir,'results.pkl',MODEL_VERSION,PREDICTION_KIND)
    if MAP_WEEK >= len(data['ends']): raise ValueError('MAP_WEEK out of study period')
    regional = pd.read_csv(results_csv(root))
    # Boss revision: both B and C must use only POST-DEVELOPMENT weeks.
    regional['window'] = regional['window'].astype(str).str.strip().str.replace('–', '-', regex=False)
    available_windows = sorted(regional['window'].unique().tolist())
    if '45-91' not in available_windows:
        raise ValueError(f'Missing post-development 45-91 regional rows. Available windows: {available_windows}')
    regional = regional.loc[(regional['window']=='45-91') &
                            regional['arm'].isin(['included','held_out'])].copy()
    regional = regional.set_index(['region','arm'])
    counties = data['c']
    cases = data['cw']
    ends = pd.to_datetime(data['ends'])
    if 'state' not in counties.columns:
        raise ValueError('Expected county state column in ks_latest/c.pkl')
    first_dates = {}
    postdev_median_dates = {}
    postdev_first_dates = {}
    postdev_reports = {}
    # A first-report week is each county's FIRST positive case week.
    # Only first reports in weeks 45--91 contribute to post-development
    # x-axis medians, so no 0--44 reports affect the B/C date positions.
    first_positive = np.where((cases > 0).any(axis=1),
                              (cases > 0).argmax(axis=1), -1)
    if len(first_positive) != len(counties):
        raise ValueError('County-case matrix rows do not match county metadata')
    for region, states in STATES.items():
        idx = counties['state'].isin(states).to_numpy()
        weeks = first_positive[idx]
        valid = weeks[weeks >= 0]
        if len(valid) == 0:
            raise ValueError(f'No first report in {region}')
        first_dates[region] = pd.Timestamp(ends[int(valid.min())]).normalize()
        post_weeks = weeks[(weeks >= 45) & (weeks <= 91)]
        if len(post_weeks) == 0:
            raise ValueError(f'No post-development first reports in {region}')
        postdev_reports[region] = len(post_weeks)
        postdev_first_dates[region] = pd.Timestamp(ends[int(post_weeks.min())]).normalize()
        # Use week indices, NOT datetime integer representations. Pandas 2.x/3.x
        # may store datetime indexes at different resolutions (ns or us).
        # Passing a microsecond timestamp integer to pd.Timestamp() assumes
        # nanoseconds and silently moves the date back to January 1970.
        # Interpolate halfway between adjacent week-end dates when the median
        # falls between two weeks (even number of first reports).
        median_week = float(np.median(post_weeks))
        lo = int(np.floor(median_week))
        hi = int(np.ceil(median_week))
        fraction = median_week - lo
        postdev_median_dates[region] = (
            pd.Timestamp(ends[lo]) +
            (pd.Timestamp(ends[hi]) - pd.Timestamp(ends[lo])) * fraction
        ).normalize()
    if X_AXIS_MODE == 'median':
        xdates = postdev_median_dates
    else:
        xdates = postdev_first_dates
    for region, date in xdates.items():
        if not pd.Timestamp(ends[45]) <= date <= pd.Timestamp(ends[91]):
            raise ValueError(
                f'Invalid post-development x-axis date for {region}: {date}. '
                'Expected a date between weeks 45 and 91.'
            )
        print(f'X-AXIS VERIFIED: {region}: {date:%Y-%m-%d}')
    if sum(postdev_reports.values()) != 190:
        raise ValueError(f'Post-development county first-report audit: expected '
                         f'190 nationally, got {sum(postdev_reports.values())}; '
                         f'check county-week definitions before plotting')

    for r in REGIONS:
        for a in ('included','held_out'):
            if (r,a) not in regional.index: raise KeyError(f'Missing regional result: {r}/{a}')

    geometry = geom.load_geography(county_geojson(root), set(data['fips']))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig = plt.figure(figsize=(17.5,8.9),facecolor='white')

    # Map left with compact two-row legend below. Week 55: national ranking.
    # Independently checked weekly_capture.csv: 8 events / 4 top-10 / 6 top-25.
    # B/C are post-development (weeks 45--91), NOT the original 8--91 metrics.
    ax_map = fig.add_axes([0.018,0.205,0.58,0.73])
    selected = plot_national_county_map(ax_map,data,MAP_WEEK,geometry)
    fig.text(0.026,0.947,'A',fontsize=22,fontweight='bold')
    handles = [
        Patch(facecolor=ORANGE,edgecolor='#aaaaaa',label='Highest-risk 10%'),
        Patch(facecolor=PALE,edgecolor='#aaaaaa',label='Risk rank 10–25%'),
        Patch(facecolor=GREY,edgecolor='#aaaaaa',label='Previously reporting'),
        Patch(facecolor='white',edgecolor='#aaaaaa',label='Other eligible county'),
        Patch(facecolor=OUTSIDE,edgecolor='#aaaaaa',label='Not in study area'),
        Line2D([],[],marker='*',markersize=12,linestyle='None',color=BLUE,label='First report: top 10%'),
        Line2D([],[],marker='D',markersize=7,linestyle='None',color=TEAL,label='First report: 10–25%'),
        Line2D([],[],marker='X',markersize=8,linestyle='None',color=BLACK,label='First report: outside top 25%'),
    ]
    map_leg = fig.add_axes([0.010,0.115,0.617,0.125]);map_leg.axis('off')
    map_leg.legend(handles=handles,ncol=4,loc='center',frameon=False,
                   fontsize=10.9,columnspacing=0.78,labelspacing=1.0,
                   handlelength=1.3,handletextpad=.45)

    # Right-hand panels, with the mockup's symbols and legends.
    ax_b = fig.add_axes([0.670,0.590,0.310,0.330])
    ax_c = fig.add_axes([0.670,0.155,0.310,0.305])
    fig.text(0.643,0.933,'B',fontsize=22,fontweight='bold')
    fig.text(0.643,0.471,'C',fontsize=22,fontweight='bold')

    # Presentation-only horizontal offsets for regions with almost identical
    # median first-report dates. The DATA, dates, metrics, and CI stay unchanged;
    # the regional group center can move by at most 10 days, before within-group dodge.
    # This visual offset is disclosed in the printed audit and figure caption.
    actual_numdates = {
        r: mdates.date2num(xdates[r].to_pydatetime()) for r in REGIONS
    }
    xoffsets = {r: 0.0 for r in REGIONS}
    ordered = sorted(REGIONS, key=lambda r: actual_numdates[r])
    groups = []
    group = [ordered[0]]
    for r in ordered[1:]:
        if actual_numdates[r] - actual_numdates[group[-1]] <= 25:
            group.append(r)
        else:
            groups.append(group)
            group = [r]
    groups.append(group)
    for cluster in groups:
        if len(cluster) > 1:
            # Evenly spread close regional groups; maximum ±10 days for pairs.
            offsets = np.linspace(-10, 10, len(cluster))
            for r, delta in zip(cluster, offsets):
                xoffsets[r] = float(delta)

    for region in REGIONS:
        color = COLORS[region]
        x = actual_numdates[region] + xoffsets[region]
        for arm, dx in [('held_out',-2.1),('included',2.1)]:
            row=regional.loc[(region,arm)]
            inc=arm=='included'
            # Panel B: four evenly spaced positions (-7.5, -2.5, +2.5, +7.5 days).
            # Panel C retains its original arm dodge (dx).
            dx_b = PANEL_B_ARM_DODGE_DAYS if inc else -PANEL_B_ARM_DODGE_DAYS
            for key,marker,metric_dx in [('capture10','o',-PANEL_B_METRIC_DODGE_DAYS),
                                         ('capture25','s', PANEL_B_METRIC_DODGE_DAYS)]:
                interval(ax_b,x+dx_b+metric_dx,row[key],row[key+'_ci_low'],row[key+'_ci_high'],color,marker,inc)
            interval(ax_c,x+dx,row['auc'],row['auc_ci_low'],row['auc_ci_high'],color,'^',inc)

    plotted_dates = sorted(set(xdates.values()))
    if X_AXIS_MODE=='first':
        # Ticks are ACTUAL reported region dates, never stray 15th-of-month ticks.
        ticks=[mdates.date2num(x.to_pydatetime()) for x in plotted_dates]
        labels=[x.strftime('%b %d') for x in plotted_dates]
        date_label='First county-report date (weeks 45–91)'
    else:
        # Dates in mockup: readable monthly/quarterly labels over a wider axis.
        locator=mdates.MonthLocator(interval=2)
        ticks=None
        date_label='Median date of first county report (weeks 45–91)'

    for ax in (ax_b,ax_c):
        d0 = min(actual_numdates[r] + xoffsets[r] for r in REGIONS)
        d1 = max(actual_numdates[r] + xoffsets[r] for r in REGIONS)
        padx=max(14,(d1-d0)*.08)
        if ax is ax_b:
            padx=max(padx, PANEL_B_ARM_DODGE_DAYS + PANEL_B_METRIC_DODGE_DAYS + 4)
        ax.set_xlim(d0-padx,d1+padx)
        if ticks is not None:
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels,fontsize=12)
        else:
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            ax.tick_params(axis='x',labelsize=11)
        ax.set_xlabel(date_label,fontsize=12)
        ax.grid(axis='both',color='#e6e9ec',linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y',labelsize=11)
    ax_b.set_ylim(0,105);ax_b.set_ylabel('First reports captured (%)',fontsize=12)
    ax_b.set_yticks([0,20,40,60,80,100]);ax_b.set_yticklabels([f'{i}%' for i in [0,20,40,60,80,100]])
    # Boss revision: show both 10% and 25% chance lines clearly.
    ax_b.axhline(10,color='#454545',linewidth=1.65,linestyle=(0,(2,2)),zorder=3)
    ax_b.axhline(25,color='#454545',linewidth=1.8,linestyle=(0,(7,3)),zorder=3)
    ax_c.set_ylim(.4,1.0);ax_c.set_ylabel('AUC',fontsize=12)
    ax_c.axhline(.5,color='#454545',linewidth=1.7,linestyle=(0,(7,3)),zorder=3)

    leg_b=[
        Line2D([],[],marker='o',color='#444444',linestyle='None',label='Highest-risk 10%'),
        Line2D([],[],marker='s',color='#444444',linestyle='None',label='Highest-risk 25%'),
        Line2D([],[],marker='o',color='#444444',linestyle='None',label='Fitted without region'),
        Line2D([],[],marker='o',markerfacecolor='white',color='#444444',linestyle='None',label='Fitted with region'),
    ]
    ax_b.legend(handles=leg_b,ncol=2,loc='lower left',
                bbox_to_anchor=(0.01,1.015),fontsize=9.7,frameon=False,
                handletextpad=.4,columnspacing=0.9,borderaxespad=0)
    # Compact, evenly spaced colored label key INSIDE panel C, below the
    # AUC=0.5 reference line. These are labels, not x-position annotations:
    # their positions are fixed to avoid overlapping when dates are clustered.
    for xpos, region in zip((0.10, 0.30, 0.50, 0.70, 0.90), REGIONS):
        ax_c.text(xpos, 0.047, region,
                  transform=ax_c.transAxes,
                  color=COLORS[region], fontsize=10.0, fontweight='bold',
                  ha='center', va='center', zorder=7,
                  bbox=dict(facecolor='white', edgecolor='none',
                            alpha=0.90, pad=1.5))
    # Save to the preferred project folder. On Windows/Spyder, if the
    # directory cannot be written to, fall back to a short local folder.
    output = root / 'regional_leave_one_out_2026' / 'figures'
    fallback = Path.home() / 'Figure2_output'
    saved_dir = None
    last_error = None
    for candidate in (output, fallback):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            # Explicit write test: failure here is a filesystem issue,
            # not a model/plotting issue.
            check = candidate / '_figure2_write_test.tmp'
            with check.open('w', encoding='utf-8') as fp:
                fp.write('ok')
            check.unlink()
            png_file = candidate / 'Figure2_national_map_week55_postdevelopment_NO_NOTE_DODGE.png'
            pdf_file = candidate / 'Figure2_national_map_week55_postdevelopment_NO_NOTE_DODGE.pdf'
            print('Saving PNG to:', repr(str(png_file)))
            fig.savefig(str(png_file), dpi=250, facecolor='white')
            print('Saving PDF to:', repr(str(pdf_file)))
            fig.savefig(str(pdf_file), facecolor='white')
            saved_dir = candidate
            break
        except (OSError, ValueError) as exc:
            print(f'Could not save in {candidate}: {type(exc).__name__}: {exc}')
            last_error = exc
    plt.close(fig)
    if saved_dir is None:
        raise RuntimeError('Figure could not be saved in the project folder or home folder') from last_error
    base = saved_dir / 'Figure2_national_map_week55_postdevelopment_NO_NOTE_DODGE'
    pd.DataFrame([{'region':r,'first_report_week_ending':first_dates[r].date(),
                   'plotted_date':xdates[r].date(),'x_axis_mode':X_AXIS_MODE,
                   'postdev_first_report_count':postdev_reports[r],
                   'visual_horizontal_offset_days':xoffsets[r],
                   'evaluation_window':'45-91'}
                  for r in REGIONS]).to_csv(str(base)+'_dates.csv',index=False)
    pd.DataFrame([{'map_week':MAP_WEEK,'map_week_ending':selected['date'],
                   'ranking_scope':'national','at_risk':selected['nrisk'],
                   'first_reports':selected['events'],'hits_top10':selected['hit10'],
                   'hits_top25':selected['hit25']}]).to_csv(str(base)+'_map_audit.csv',index=False)
    regional.reset_index().to_csv(str(base)+'_regional_audit.csv',index=False)
    print('REGIONAL PANELS: post-development weeks 45--91 ONLY')
    for r in REGIONS:
        print(f'PLOTTING OFFSET: {r}: {xoffsets[r]:+.1f} days; observed median date {xdates[r]:%Y-%m-%d}')
    print('SAVED:', str(base.with_suffix('.png')))
    print('SAVED:', str(base.with_suffix('.pdf')))
    if MAP_WEEK == 55:
        print('EXPECTED from saved national weekly summary: 8 reports / 4 top10 / 6 top25')
        if (int(selected['events']), int(selected['hit10']), int(selected['hit25'])) != (8, 4, 6):
            print('WARNING: live map ranking does not match saved weekly summary; verify before publishing')
    print('MAP AUDIT: national DG+PCS rank; week',MAP_WEEK,
          '; first reports',selected['events'],'; top 10',selected['hit10'],
          '; top 25',selected['hit25'])
    for r in REGIONS:
        print(r,'first report week-ending:',first_dates[r].date(),
              '| postdev x date plotted:',xdates[r].date(),
              '| postdev first reports:',postdev_reports[r])


if __name__=='__main__':
    main()
