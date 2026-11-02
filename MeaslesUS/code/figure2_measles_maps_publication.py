#!/usr/bin/env python3
"""Publication-quality replacement for manuscript Figure 2 (two forecast maps).

This deliberately uses the SAVED predictions, not model refits or newly inferred risks:
 A: DG+PCS (boss V2), calibrated, pooled rolling prediction for week 11;
    historical case counts from the retrospective ks_latest dataset.
 B: DG+PCS (boss V2), historical-surveillance snapshot prediction for week 90.

REQUIRED INPUTS relative to --project-root:
  ks_latest/c.pkl
  ks_latest/cw.npy
  ks_latest/results.pkl
  vintage/vintage_results.pkl
  geojson-counties-fips.json  [or resfig/geojson-counties-fips.json]

RUN (once inputs are present):
  %run code/figure2_measles_maps_publication.py ks_latest
  # or: python code/figure2_measles_maps_publication.py ks_latest

OUTPUTS in <project-root>/figures_publication/:
  Figure2_DG_PCS_forecast_maps.pdf  (vector; preferred for LaTeX)
  Figure2_DG_PCS_forecast_maps.svg  (vector)
  Figure2_DG_PCS_forecast_maps.png  (600 dpi)
  Figure2_DG_PCS_map_counts.csv    (numerical audit)

Requires only numpy, pandas, and matplotlib; no geopandas, shapely, or pyproj.
The input FIPS order is assumed consistent across c.pkl, results.pkl,
and vintage_results.pkl, as in the uploaded original mapfig.py.

IMPORTANT: The Week-11 map is a regional zoom of a NATIONWIDE ranking.
Thus the summary counts (11/15) include events outside the visible zoom.
The Week-90 map uses a different, snapshot-based outcome definition.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import urlencode

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath
from matplotlib.collections import PatchCollection
import numpy as np
import pandas as pd

# Accessible, print-friendly, high-contrast colors (no heatmap or misleading gradient).
COLOR_NOT_MODELED = '#E5E8EB'
COLOR_AT_RISK = '#FFFFFF'
COLOR_PRIOR = '#8B959F'
COLOR_FLAGGED = '#E9A53C'
COLOR_HIT = '#154A85'
COLOR_MISS = '#202A33'
COLOR_COUNTY_BORDER = '#C6CCD2'
COLOR_STATE_BORDER = '#505C65'

FIPS_FOCAL = {'48', '35', '20'}  # TX, NM, KS
# Spherical Albers equal-area map projection, implemented directly in numpy.
# This avoids installing geopandas/pyproj in the user's Spyder environment.
ALBERS_STD_PARALLELS = (29.5, 45.5)
ALBERS_CENTRAL_LAT = 37.5
ALBERS_CENTRAL_LON = -96.0


def get_paths(root: Path, tag: str, geojson_arg: Path | None, output_arg: Path | None):
    # Check the saved model files BEFORE attempting a network download, so a
    # missing data file is reported accurately instead of as a geometry error.
    paths = {
        'county': root / tag / 'c.pkl',
        'cases': root / tag / 'cw.npy',
        'results': root / tag / 'results.pkl',
        'vintage': root / 'vintage' / 'vintage_results.pkl',
    }
    missing = [f'  {key}: {path}' for key, path in paths.items()
               if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            'The script needs these saved outputs from your original project:\n'
            + '\n'.join(missing)
            + '\nDo not refit or fabricate predictions: locate or recreate the original outputs first.'
        )

    if geojson_arg is not None:
        shapes = geojson_arg.resolve()
    else:
        candidates = [root / 'resfig' / 'geojson-counties-fips.json',
                      root / 'geojson-counties-fips.json',
                      root / 'data' / 'geojson-counties-fips.json',
                      root / 'in' / 'geojson-counties-fips.json']
        shapes = next((x for x in candidates if x.is_file()), candidates[0])
        if not shapes.is_file():
            print('County GeoJSON not found; attempting download (one time only)...', flush=True)
            urls = [
                'https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json',
                'https://cdn.jsdelivr.net/gh/plotly/datasets@master/geojson-counties-fips.json',
            ]
            errors = []
            for url in urls:
                try:
                    with urlopen(url, timeout=25) as response:
                        content = response.read()
                    check = json.loads(content.decode('utf-8'))
                    if (check.get('type') != 'FeatureCollection' or
                            len(check.get('features', [])) < 3000):
                        raise ValueError('Not the expected nationwide county GeoJSON.')
                    shapes.parent.mkdir(parents=True, exist_ok=True)
                    shapes.write_bytes(content)
                    print('Saved county boundaries:', shapes, flush=True)
                    break
                except Exception as exc:
                    errors.append(f'{url}: {exc}')
            if not shapes.is_file():
                raise FileNotFoundError(
                    'County boundary file is absent and both download mirrors failed.\n'
                    'Open https://github.com/plotly/datasets/blob/master/geojson-counties-fips.json '
                    'in your browser, click Download raw file, and save it as:\n'
                    f'  {shapes}\n'
                    'Then run the SAME command again; no software installation is needed.\n'
                    + '\n'.join(errors)
                )
    paths['shapes'] = shapes
    if not shapes.is_file():
        raise FileNotFoundError(f'County GeoJSON does not exist: {shapes}')
    out = output_arg.resolve() if output_arg is not None else root / 'figures_publication'
    out.mkdir(parents=True, exist_ok=True)
    return paths, out


def fips_str(values):
    return pd.Series(values).astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(5).to_numpy()


def rank_top10(county_indices, labels, scores, county_fips):
    """Reproduce the original two-map script's per-week fixed-seed tie breaking."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if len(scores) == 0 or not np.isfinite(scores).all():
        raise ValueError('Missing, nonfinite, or empty saved prediction vector.')
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Unexpected first-case outcome labels.')
    ties = np.random.default_rng(1).random(len(scores))
    order = np.lexsort((ties, -scores))
    n_top = max(1, int(np.ceil(0.10 * len(scores))))
    chosen = set(county_fips[np.asarray(county_indices)[order[:n_top]]])
    cases = set(county_fips[np.asarray(county_indices)[labels == 1]])
    return chosen, cases


def prepare_inputs(paths):
    c = pd.read_pickle(paths['county'])
    cases = np.load(paths['cases'])
    res = pd.read_pickle(paths['results'])
    vintage = pd.read_pickle(paths['vintage'])
    county_fips = fips_str(c['fips'])
    if len(set(county_fips)) != len(county_fips):
        raise ValueError('c.pkl has duplicated FIPS; unable to draw county-level events accurately.')
    if cases.shape[0] != len(county_fips):
        raise ValueError('cw.npy is not aligned with c.pkl.')

    # A: 2025-03-21, nationwide weekly ranking with Southwest map zoom.
    t_a = 11
    is_week_a = np.asarray(res['lab'], bool) & (np.asarray(res['tt']) == t_a)
    i_a = np.flatnonzero(is_week_a)
    scores_a = np.asarray(res['res']['pooled']['cal']['V2'])[i_a]
    indices_a = np.asarray(res['ii'])[i_a]
    labels_a = np.asarray(res['y'])[i_a]
    flag_a, event_a = rank_top10(indices_a, labels_a, scores_a, county_fips)
    prior_a = set(county_fips[(cases[:, :t_a].sum(axis=1) > 0)])

    # B: 2026-09-25, model evaluated with actual historical surveillance versions.
    v = vintage['V']
    t_b = 90
    i_b = np.flatnonzero(np.asarray(v['tt']) == t_b)
    scores_b = np.asarray(vintage['preds']['V2'])[i_b]
    indices_b = np.asarray(v['ii'])[i_b]
    labels_b = np.asarray(v['y'])[i_b]
    flag_b, event_b = rank_top10(indices_b, labels_b, scores_b, county_fips)
    at_risk_b = set(county_fips[indices_b])
    prior_b = set(county_fips) - at_risk_b

    panels = [
        dict(name='A', date='21 March 2025', week=t_a,
             subtitle='West Texas wave  |  regional zoom',
             at_risk=set(county_fips[indices_a]), flags=flag_a, prior=prior_a,
             events=event_a, n_rows=len(i_a), dataset='Retrospective rolling forecast',
             extent=(-109.6, -93.0, 25.4, 41.2)),
        dict(name='B', date='25 September 2026', week=t_b,
             subtitle='Nationwide spread  |  historical snapshot',
             at_risk=at_risk_b, flags=flag_b, prior=prior_b,
             events=event_b, n_rows=len(i_b), dataset='Archived-surveillance snapshot forecast',
             extent=(-125.0, -66.5, 24.2, 49.6)),
    ]
    model_points = {}
    if {'INTPTLONG', 'INTPTLAT'}.issubset(c.columns):
        lons = pd.to_numeric(c['INTPTLONG'], errors='coerce').to_numpy()
        lats = pd.to_numeric(c['INTPTLAT'], errors='coerce').to_numpy()
        ok = np.isfinite(lons) & np.isfinite(lats)
        px, py = albers(lons[ok], lats[ok])
        model_points = dict(zip(county_fips[ok], zip(px, py)))
    return panels, set(county_fips), model_points


def audit(panels, study_fips, strict=True):
    # These numbers are reported in the original Oct 6 model report, section 15.
    expected = {'A': (2126, 213, 15, 11), 'B': (1827, 183, 19, 12)}
    out = []
    for panel in panels:
        if not panel['flags'] <= panel['at_risk']:
            raise ValueError("Forecast includes a county not in the week's risk set.")
        if panel['events'] & panel['prior']:
            raise ValueError('A first-case event county was marked previously affected.')
        if not (panel['at_risk'] <= study_fips and panel['events'] <= study_fips):
            raise ValueError('County indices do not align with study FIPS.')
        observed = (panel['n_rows'], len(panel['flags']), len(panel['events']),
                    len(panel['flags'] & panel['events']))
        if strict and observed != expected[panel['name']]:
            raise RuntimeError(
                f"Panel {panel['name']}: computed at-risk, flagged, events, hits = {observed}, "
                f"but boss's map source reports {expected[panel['name']]}. "
                'Check model version, historical snapshot, row alignment and tie-breaking '
                'before publishing. To plot a different run intentionally, pass --allow-different-counts.'
            )
        out.append(dict(panel=panel['name'], week=panel['week'],
                        forecast_type=panel['dataset'], at_risk=observed[0],
                        top_10_counties=observed[1], first_case_events=observed[2],
                        first_case_hits=observed[3], first_case_misses=observed[2]-observed[3],
                        capture_pct=round(100*observed[3]/observed[2], 3)))
    return pd.DataFrame(out)


def extract_polygons(geometry):
    """Yield raw coordinate rings for each Polygon or MultiPolygon in GeoJSON.

    Each polygon is [exterior_ring, optional_hole_ring, ...]. No GIS packages.
    """
    kind = geometry.get('type')
    coords = geometry.get('coordinates', [])
    if kind == 'Polygon':
        if coords:
            yield coords
    elif kind == 'MultiPolygon':
        for polygon in coords:
            if polygon:
                yield polygon
    else:
        raise ValueError(f'Unexpected county geometry: {kind!r}')


def _county_fips_from_feature(feature):
    """Read either Plotly or Census GEOID, preserving the leading zero."""
    properties = feature.get('properties') or {}
    value = properties.get('GEOID') or feature.get('id') or properties.get('geoid')
    return str(value).zfill(5) if value is not None else ''


def _download_current_county_geography(missing, cache_file):
    """Get ONLY the missing/changed 2024 Census geography; no GIS libraries.

    Primarily needed because Plotly's county GeoJSON has Connecticut's
    historical eight counties, whereas current 2024 Census/geography data
    contain nine Connecticut planning regions (09110 through 09190).
    """
    if cache_file.is_file():
        print('Using cached 2024 Census county boundary corrections:', cache_file, flush=True)
        with cache_file.open('r', encoding='utf-8') as fh:
            return json.load(fh)

    # Download all of Connecticut's current county equivalents (not just the
    # nine missing IDs) so outdated counties can be replaced completely.
    ct_needed = any(fips.startswith('09') for fips in missing)
    other = sorted(fips for fips in missing if not fips.startswith('09'))
    clauses = []
    if ct_needed:
        clauses.append("STATE='09'")
    if other:
        items = ','.join("'" + fips + "'" for fips in other)
        clauses.append('GEOID IN (' + items + ')')
    where = ' OR '.join('(' + clause + ')' for clause in clauses)
    params = {'where': where, 'outFields': 'GEOID,STATE,NAME',
              'outSR': '4326', 'returnGeometry': 'true', 'f': 'geojson'}
    base_urls = [
        'https://tigerweb.geo.census.gov/arcgis/rest/services/Generalized_ACS2024/State_County/MapServer/12/query',
        'https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/State_County/MapServer/11/query',
    ]
    errors = []
    for base in base_urls:
        url = base + '?' + urlencode(params)
        try:
            request = Request(url, headers={'User-Agent': 'Mozilla/5.0 (scientific county map)'})
            with urlopen(request, timeout=55) as response:
                raw = response.read()
            data = json.loads(raw.decode('utf-8-sig'))
            if data.get('error'):
                raise RuntimeError('Census API: ' + str(data['error']))
            if data.get('type') != 'FeatureCollection':
                raise ValueError('Census returned no GeoJSON FeatureCollection.')
            fips = {_county_fips_from_feature(f) for f in data.get('features', [])}
            if not missing.issubset(fips):
                raise ValueError('Census returned a partial set of county boundaries; missing: ' +
                                 ', '.join(sorted(missing - fips)))
            if ct_needed and not {f'09{i}' for i in range(110, 200, 10)}.issubset(fips):
                raise ValueError('Census response did not include all nine Connecticut planning regions.')
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data), encoding='utf-8')
            print('Downloaded current county boundaries from the U.S. Census Bureau:',
                  len(data.get('features', [])), 'updated geometries', flush=True)
            return data
        except Exception as exc:
            errors.append(f'{base}: {type(exc).__name__}: {exc}')

    raise RuntimeError(
        'The saved 2024 Census boundary corrections are missing and Census downloads failed. '
        'Your forecast results and event counts are already complete; no models need refitting.\n'
        'Connection details:\n' + '\n'.join(errors) + '\n'
        'If the Census site is temporarily unavailable, try running ONLY the figure script later.'
    )


def load_geography(path: Path, needed_fips: set[str]):
    """Combine legacy national county GeoJSON with current Census boundaries."""
    with path.open('r', encoding='utf-8') as fh:
        data = json.load(fh)
    counties = {}
    for feature in data.get('features', []):
        fid = _county_fips_from_feature(feature)
        if len(fid) != 5 or not fid.isdigit():
            continue
        geometry = feature.get('geometry')
        if geometry and geometry.get('type') in ('Polygon', 'MultiPolygon'):
            if fid in counties:
                raise ValueError(f'Duplicate county FIPS in original GeoJSON: {fid}')
            counties[fid] = geometry
    if len(counties) < 3000:
        raise ValueError(f'Expected national county GeoJSON (>3000 features), found {len(counties)}.')

    missing = needed_fips - counties.keys()
    if missing:
        print('Outdated county boundaries: missing', len(missing), 'county-equivalent FIPS:',
              ', '.join(sorted(missing)), flush=True)
        corrections = _download_current_county_geography(
            set(missing), path.parent / 'census_2024_boundary_corrections.geojson')
        feats = corrections.get('features', [])
        current = {}
        for feature in feats:
            fid = _county_fips_from_feature(feature)
            geom = feature.get('geometry')
            if len(fid) == 5 and fid.isdigit() and geom and geom.get('type') in ('Polygon', 'MultiPolygon'):
                current[fid] = geom
        if missing.intersection({f for f in missing if f.startswith('09')}):
            # The new CT regions do not align with the historical CT counties.
            # Remove the old eight CT polygons to prevent overlapping maps.
            for fips in [f for f in counties if f.startswith('09')]:
                del counties[fips]
        counties.update(current)

    absent = sorted(needed_fips - counties.keys())
    if absent:
        raise ValueError('Even after fetching 2024 Census boundaries, some county shapes are missing: '
                         + ', '.join(absent))
    print('Map geography verified: all', len(needed_fips), 'model counties have polygons.', flush=True)
    return counties

def albers(lon, lat):
    """Spherical Albers equal-area projection, returns planar meters."""
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    phi_1, phi_2 = np.deg2rad(ALBERS_STD_PARALLELS)
    phi_0 = np.deg2rad(ALBERS_CENTRAL_LAT)
    lam_0 = np.deg2rad(ALBERS_CENTRAL_LON)
    n = (np.sin(phi_1) + np.sin(phi_2)) / 2.0
    C = np.cos(phi_1)**2 + 2*n*np.sin(phi_1)
    radius = 6371008.8
    rho = radius*np.sqrt(np.maximum(0, C - 2*n*np.sin(np.deg2rad(lat)))) / n
    rho_0 = radius*np.sqrt(C - 2*n*np.sin(phi_0)) / n
    delta = n*(np.deg2rad(lon) - lam_0)
    return rho*np.sin(delta), rho_0-rho*np.cos(delta)


def polygon_path(raw_rings):
    """Construct a projected Matplotlib Path from GeoJSON rings.

    The original ring coordinates are vectorized and no optional geometry
    libraries are imported. Holes are supported by reversed winding order.
    """
    segments, commands = [], []
    for ring_index, ring in enumerate(raw_rings):
        xy = np.asarray(ring, dtype=float)
        if xy.ndim != 2 or xy.shape[0] < 4:
            continue
        x, y = albers(xy[:, 0], xy[:, 1])
        verts = np.column_stack([x, y])
        if not np.allclose(verts[0], verts[-1]):
            verts = np.vstack([verts, verts[0]])
        # Nonzero winding: holes must run opposite to the exterior ring.
        signed_area = np.sum(verts[:-1, 0] * verts[1:, 1] -
                             verts[1:, 0] * verts[:-1, 1])
        desired_positive = ring_index == 0
        if (signed_area > 0) != desired_positive:
            verts = verts[::-1]
        codes = np.full(len(verts), MplPath.LINETO, dtype=np.uint8)
        codes[0] = MplPath.MOVETO
        codes[-1] = MplPath.CLOSEPOLY
        segments.append(verts)
        commands.append(codes)
    if not segments:
        return None
    return MplPath(np.concatenate(segments), np.concatenate(commands))


def border_segments(counties, extent):
    """Find visible state borders from shared county boundary segments.

    Edges appearing on the boundary of counties from two states, or on the
    outside of a state, form its outline. This works with the public Plotly
    county GeoJSON and requires no polygon-union/GIS library.
    """
    lon_lo, lon_hi, lat_lo, lat_hi = extent
    margin = 1.5
    edges = {}
    for fips, geom in counties.items():
        st = fips[:2]
        for polygon in extract_polygons(geom):
            outer = polygon[0]
            for a, b in zip(outer, outer[1:]):
                if (max(a[0], b[0]) < lon_lo-margin or
                    min(a[0], b[0]) > lon_hi+margin or
                    max(a[1], b[1]) < lat_lo-margin or
                    min(a[1], b[1]) > lat_hi+margin):
                    continue
                start = (round(a[0], 5), round(a[1], 5))
                end = (round(b[0], 5), round(b[1], 5))
                if start == end:
                    continue
                key = (start, end) if start < end else (end, start)
                if key not in edges:
                    edges[key] = set()
                edges[key].add(st)
    lines = []
    # A segment without an adjacent county is on the country's coastline
    # or border. A segment used by counties from separate states is a state
    # border. We additionally use count to remove ordinary shared county
    # boundaries; this avoids mistaking one-state internal edges for borders.
    for (a, b), adjacent_states in edges.items():
        if len(adjacent_states) > 1:
            x, y = albers([a[0], b[0]], [a[1], b[1]])
            lines.append(np.column_stack([x, y]))
    return lines


def internal_point(fips, geom, model_points):
    """Choose a marker location using the county's official internal point."""
    if fips in model_points:
        return model_points[fips]
    # Fallback for counties outside the analytic panel: centroid of the
    # largest county polygon's exterior ring in projected coordinates.
    best_area, best_xy = -1, None
    for rings in extract_polygons(geom):
        xy = np.asarray(rings[0], dtype=float)
        if len(xy) < 4:
            continue
        x, y = albers(xy[:, 0], xy[:, 1])
        area = abs(np.sum(x[:-1]*y[1:] - x[1:]*y[:-1]))
        if area > best_area:
            best_area, best_xy = area, (float(np.mean(x)), float(np.mean(y)))
    if best_xy is None:
        raise ValueError(f'No geometry available to locate event county {fips}')
    return best_xy

def projected_limits(box):
    lon_min, lon_max, lat_min, lat_max = box
    side = np.linspace(0, 1, 50)
    lons = np.r_[np.full(50, lon_min), np.full(50, lon_max),
                 lon_min+(lon_max-lon_min)*side, lon_min+(lon_max-lon_min)*side]
    lats = np.r_[lat_min+(lat_max-lat_min)*side, lat_min+(lat_max-lat_min)*side,
                 np.full(50, lat_min), np.full(50, lat_max)]
    x, y = albers(lons, lats)
    return (float(x.min()), float(x.max())), (float(y.min()), float(y.max()))


def plot_panel(ax, panel, counties, study_fips, model_points):
    paths, colors = [], []
    xlim, ylim = projected_limits(panel['extent'])
    for fips, geom in counties.items():
        face = COLOR_NOT_MODELED if fips not in study_fips else COLOR_AT_RISK
        if fips in panel['prior']:
            face = COLOR_PRIOR
        if fips in panel['flags']:
            face = COLOR_FLAGGED
        for polygon in extract_polygons(geom):
            # Skip polygons well outside the panel to keep high-res exports fast.
            coords = np.asarray(polygon[0], dtype=float)
            if (coords[:, 0].max() < panel['extent'][0]-1 or
                coords[:, 0].min() > panel['extent'][1]+1 or
                coords[:, 1].max() < panel['extent'][2]-1 or
                coords[:, 1].min() > panel['extent'][3]+1):
                continue
            path = polygon_path(polygon)
            if path is not None:
                paths.append(path)
                colors.append(face)
    # PatchCollection does not accept a list of Paths directly; simple
    # PathPatch objects are safe even without GIS libraries.
    from matplotlib.patches import PathPatch
    patches = [PathPatch(path) for path in paths]
    ax.add_collection(PatchCollection(patches, facecolor=colors,
                                     edgecolor=COLOR_COUNTY_BORDER,
                                     linewidths=0.16, antialiased=True, zorder=1))

    # Draw distinct state outlines on top of county linework using edges
    # with neighboring counties belonging to different states.
    from matplotlib.collections import LineCollection
    state_lines = border_segments(counties, panel['extent'])
    if state_lines:
        ax.add_collection(LineCollection(state_lines, colors=COLOR_STATE_BORDER,
                                         linewidths=0.72, zorder=2))

    for found, marker, color, size in [(False, 'X', COLOR_MISS, 62),
                                       (True, '*', COLOR_HIT, 130)]:
        selected = ((panel['events'] & panel['flags']) if found
                    else (panel['events'] - panel['flags']))
        if not selected:
            continue
        xy = np.array([internal_point(fips, counties[fips], model_points)
                       for fips in sorted(selected)], dtype=float)
        ax.scatter(xy[:, 0], xy[:, 1], marker=marker, s=size, color=color,
                   edgecolors='white', linewidths=0.9, zorder=4)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    # Panel letters identify the panels for the manuscript caption; no subplot
    # titles, summary boxes, or descriptive text are printed over the maps.
    ax.text(0.012, 0.985, panel['name'], transform=ax.transAxes,
            ha='left', va='top', fontsize=11, fontweight='normal',
            color='#17212B', zorder=6)

def make_figure(panels, county, study_fips, model_points, output_dir):
    matplotlib.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'pdf.fonttype': 42,      # editable text instead of Type 3 glyphs
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
    })
    fig, axs = plt.subplots(1, 2, figsize=(13.8, 6.2),
                            gridspec_kw={'width_ratios': [0.9, 1.5]})
    for ax, panel in zip(axs, panels):
        plot_panel(ax, panel, county, study_fips, model_points)

    legend = [
        Patch(facecolor=COLOR_FLAGGED, edgecolor=COLOR_COUNTY_BORDER,
              label='Highest-risk 10% of counties'),
        Line2D([0], [0], marker='*', linestyle='none', color='none',
               markerfacecolor=COLOR_HIT, markeredgecolor='white',
               markersize=13, label='First report: captured'),
        Line2D([0], [0], marker='X', linestyle='none', color='none',
               markerfacecolor=COLOR_MISS, markeredgecolor='white',
               markersize=9, label='First report: not captured'),
        Patch(facecolor=COLOR_AT_RISK, edgecolor=COLOR_COUNTY_BORDER,
              label='Other counties at risk'),
        Patch(facecolor=COLOR_PRIOR, edgecolor=COLOR_COUNTY_BORDER,
              label='Previously reported case'),
        Patch(facecolor=COLOR_NOT_MODELED, edgecolor=COLOR_COUNTY_BORDER,
              label='Outside analytic states'),
    ]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(0.5, 0.025),
               ncol=3, frameon=False, fontsize=9, handlelength=1.6,
               columnspacing=1.7, labelspacing=1.0)
    # Give the maps the space previously occupied by subplot titles and the
    # explanatory note; leave room only for the common figure legend.
    fig.subplots_adjust(left=0.016, right=0.99, top=0.985, bottom=0.145,
                        wspace=0.055)
    stem = output_dir / 'Figure2_DG_PCS_forecast_maps'
    for ext, options in [('pdf', {}), ('svg', {}), ('png', {'dpi': 600})]:
        path = stem.with_suffix('.' + ext)
        fig.savefig(path, bbox_inches='tight', pad_inches=0.10, **options)
        print('Saved', path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tag', nargs='?', default='ks_latest',
                        help='Run name, e.g. ks_latest (default: ks_latest).')
    parser.add_argument('--project-root', type=Path, default=None,
                        help='Project root. Defaults to parent of the code/ directory.')
    parser.add_argument('--geojson', type=Path, default=None,
                        help='Override county boundary GeoJSON file location.')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Override output figure location.')
    parser.add_argument('--allow-different-counts', action='store_true',
                        help='Permit plotting reruns whose counts differ from the Oct 6 source report.')
    args = parser.parse_args()
    root = (args.project_root.resolve() if args.project_root is not None
            else Path(__file__).resolve().parent.parent)
    print('Project root:', root, '| dataset:', args.tag)
    paths, output_dir = get_paths(root, args.tag, args.geojson, args.output_dir)
    panels, study_fips, model_points = prepare_inputs(paths)
    audit_frame = audit(panels, study_fips, strict=not args.allow_different_counts)
    print('\nNumerical figure audit:\n', audit_frame.to_string(index=False))
    audit_frame.to_csv(output_dir / 'Figure2_DG_PCS_map_counts.csv', index=False)
    counties = load_geography(paths['shapes'], study_fips)
    make_figure(panels, counties, study_fips, model_points, output_dir)
    print('\nNote: Panel A shows a regional zoom of nationwide-ranked counties; the')
    print('11/15 event capture count includes cases outside the visible zoom.')
    print('Panel B uses historical-snapshot outcomes and is not directly comparable')
    print('to retrospective-panel events as a validation population.')


if __name__ == '__main__':
    main()
