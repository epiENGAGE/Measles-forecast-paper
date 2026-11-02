# -*- coding: utf-8 -*-
"""CREATE A NEW, EDITABLE MEASLES DASHBOARD FROM THE MODEL OUTPUTS.

Open this file in Spyder and press F5. No existing dashboard HTML/ZIP is used.
Requires only Python's standard library and TWO MODEL DATA FILES:
  map_results.sqlite  (the saved forecast runs)
  counties.geojson     (US county polygons)
If they are not found automatically, file pickers will ask for them.
OUTPUT is ONE portable, offline HTML file, which works without Python/R.

Modify settings in the next section, and/or HTML_STYLE and HTML_BODY below
for fully independent layout, visual, and playback changes.
The default output filename has ONLY_UNASSIGNED_ZERO in it: prior HTML is NOT overwritten.
This is a *visualization builder*, not a model-fitting script.
"""
from __future__ import annotations
import base64
import gzip
import html
import json
import math
import sqlite3
import struct
from collections import Counter, defaultdict
from pathlib import Path

# ===================== EDIT THE NEW DASHBOARD HERE =====================
DB_PATH = ""             # Optional: full path to map_results.sqlite
COUNTIES_PATH = ""       # Optional: full path to counties.geojson
OUTPUT_PATH = ""         # Optional: full path for generated HTML (default: *_UPDATED.html)
TITLE = "Measles Emergence Risk"
SUBTITLE = "One-week-ahead county predictions | offline"
PRIMARY_COLOR = "#1769aa"
BACKGROUND_COLOR = "#eef3f7"
PLAY_SPEED_MS = 900      # Faster = 450; slower = 1600
INITIAL_METRIC = "fixed"     # fixed 0-10% on every date, above 10% saturates; or adaptive, percentile, top10, top25
# The requested starting model settings (all remain changeable in the sidebar).
DEFAULT_DATASET = "reentry_2d"
DEFAULT_REFIT = "four_week"
DEFAULT_REENTRY_RULE = "B_local4"  # B: eligible after 4 county-level case-free weeks
DEFAULT_UNKNOWN_ALLOCATION = "population"  # Population-weighted unknown-county allocation
COMPRESS_LEVEL = 6       # 1 = faster build / larger HTML; 9 = slower / smaller
# ======================================================================


def pick_file(path_setting, filename, title):
    if path_setting:
        found = Path(path_setting).expanduser()
        if not found.is_file():
            raise FileNotFoundError(f"{title}: {found}")
        return found
    try:
        here = Path(__file__).resolve().parent
    except NameError:
        here = Path.cwd()
    places = [here, Path.cwd(), Path.home() / "Downloads",
              Path.home() / "Downloads" / "MeaslesUS",
              Path.home() / "Downloads" / "MeaslesUS" / "data"]
    for base in places:
        trial = base / filename
        if trial.is_file():
            print("Found", trial, flush=True)
            return trial
    try:
        from tkinter import Tk, filedialog
        root = Tk(); root.withdraw(); root.attributes("-topmost", True)
        name = filedialog.askopenfilename(title=title, initialdir=str(Path.home() / "Downloads"),
                                         filetypes=[(filename, filename), ("All files", "*.*")], parent=root)
        root.destroy()
    except Exception as exc:
        raise FileNotFoundError(f"Set {filename} path at the top of this script: {exc}") from exc
    if not name:
        raise FileNotFoundError(f"Cancelled: please select {filename}")
    return Path(name)


def project_geometry(path):
    """Build SVG county paths AND distinct state borders; standard library only."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("type") != "FeatureCollection":
        raise ValueError("Expected GeoJSON FeatureCollection")

    # Albers equal-area projection for contiguous US
    p1, p2, lat0, lon0 = [math.radians(v) for v in (29.5, 45.5, 37.5, -96)]
    n = (math.sin(p1) + math.sin(p2)) / 2
    C = math.cos(p1)**2 + 2*n*math.sin(p1)
    rho0 = math.sqrt(C - 2*n*math.sin(lat0))/n
    def albers(lon, lat):
        lat = math.radians(max(-88, min(88, lat)))
        theta = n*(math.radians(lon)-lon0)
        rho = math.sqrt(max(0, C-2*n*math.sin(lat)))/n
        return rho*math.sin(theta), rho0-rho*math.cos(theta)

    # Alaska's Aleutian Islands straddle the 180th meridian; a simple
    # lon/lat bounding box (or mainland-US projection) splits and shrinks AK.
    # EPSG:3338-style Alaska Albers equal-area parallels and wrapped longitude
    # place all Alaska counties into one correctly shaped, continuous inset.
    a1, a2, a_lat0, a_lon0 = [math.radians(v) for v in (55, 65, 50, -154)]
    a_n = (math.sin(a1) + math.sin(a2)) / 2
    a_C = math.cos(a1)**2 + 2*a_n*math.sin(a1)
    a_rho0 = math.sqrt(a_C - 2*a_n*math.sin(a_lat0))/a_n
    def alaska_albers(lon, lat):
        longitude = math.radians(lon)
        # This is critical: +179 degrees and -179 degrees are NEIGHBOURS.
        theta = a_n*((longitude-a_lon0+math.pi)%(2*math.pi)-math.pi)
        latitude = math.radians(max(-88, min(88, lat)))
        rho = math.sqrt(max(0, a_C-2*a_n*math.sin(latitude)))/a_n
        return rho*math.sin(theta), a_rho0-rho*math.cos(theta)

    def project(region, lon, lat):
        if region == "CONUS":
            return albers(lon, lat)
        if region == "AK":
            return alaska_albers(lon, lat)
        return lon, lat  # Hawaii uses its own separate local inset.

    features = []
    # Count undirected county-boundary segments within each state. An internal
    # county boundary appears twice; outer state edges appear once. This
    # creates distinct state outlines with NO extra map download or package.
    edges_by_state = defaultdict(Counter)
    region_points = {"CONUS": [], "AK": [], "HI": []}
    for f in data["features"]:
        pr = f.get("properties", {})
        fips = str(pr.get("STATE", "")).zfill(2)+str(pr.get("COUNTY", "")).zfill(3)
        if len(fips) != 5 or not fips.isdigit():
            continue
        # Puerto Rico is excluded from the MAP, not altered in SQLite data.
        if fips.startswith("72"):
            continue
        region = ("AK" if fips.startswith("02") else "HI" if fips.startswith("15")
                  else "CONUS")
        geometry = f.get("geometry") or {}
        if geometry.get("type") == "Polygon":
            polygons = [geometry["coordinates"]]
        elif geometry.get("type") == "MultiPolygon":
            polygons = geometry["coordinates"]
        else:
            continue
        rings = []
        for poly in polygons:
            for ring in poly:
                coords = [(float(lon), float(lat)) for lon, lat, *rest in ring]
                if len(coords) > 2:
                    rings.append(coords)
                    region_points[region].extend(coords)
        if rings:
            features.append((fips, str(pr.get("NAME", fips)), region, rings))
            for ring in rings:
                for a, b in zip(ring, ring[1:]):
                    if a != b:
                        key = (a, b) if a < b else (b, a)
                        edges_by_state[(fips[:2], region)][key] += 1

    boxes = {"CONUS": (70, 75, 1060, 580), "AK": (48, 623, 285, 148),
             "HI": (365, 655, 170, 95)}
    transforms = {}
    for region, points in region_points.items():
        if not points:
            continue
        projected = [project(region, lon, lat) for lon, lat in points]
        xs = [a for a, b in projected]; ys = [b for a, b in projected]
        xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
        ox, oy, width, height = boxes[region]
        scale = min(width/max(xmax-xmin, 1e-6), height/max(ymax-ymin, 1e-6))
        shift_x = ox + (width - scale*(xmax-xmin))/2
        shift_y = oy + (height - scale*(ymax-ymin))/2
        transforms[region] = (xmin, ymax, scale, shift_x, shift_y)

    output = []
    for fips, name, region, rings in features:
        xmin, ymax, scale, sx, sy = transforms[region]
        paths = []; sum_x = 0.0; sum_y = 0.0; nc = 0
        for ring in rings:
            pieces = []
            for lon, lat in ring:
                x, y = project(region, lon, lat)
                x = sx+(x-xmin)*scale
                y = sy+(ymax-y)*scale
                pt = f"{x:.1f},{y:.1f}"
                if not pieces or pt != pieces[-1]:
                    pieces.append(pt)
                    sum_x += x; sum_y += y; nc += 1
            if len(pieces) >= 3:
                paths.append("M" + "L".join(pieces) + "Z")
        if paths:
            output.append([fips, name, " ".join(paths), round(sum_x/max(nc,1),1),
                           round(sum_y/max(nc,1),1)])
    if len(output) < 2500:
        raise ValueError(f"Expected ~3,000 county polygons, found {len(output)}")
    # Keep state strokes *above* counties in the SVG. They never change with
    # forecast playback; only the county fill attributes are updated.
    state_outlines = []
    drawn_edges = set()
    for (state_fips, region), counts in sorted(edges_by_state.items()):
        xmin, ymax, scale, sx, sy = transforms[region]
        commands = []
        for (a, b), occurrences in counts.items():
            if occurrences != 1 or (region, a, b) in drawn_edges:
                continue
            drawn_edges.add((region, a, b))
            x1, y1 = project(region, *a)
            x2, y2 = project(region, *b)
            ax, ay = sx + (x1-xmin)*scale, sy + (ymax-y1)*scale
            bx, by = sx + (x2-xmin)*scale, sy + (ymax-y2)*scale
            # Ignore subpixel lines created by precision/rounding.
            if abs(ax-bx)+abs(ay-by) >= .2:
                commands.append(f"M{ax:.1f},{ay:.1f}L{bx:.1f},{by:.1f}")
        if commands:
            state_outlines.append([state_fips, "".join(commands)])
    print("Built geometry for", len(output), "counties and",
          len(state_outlines), "state/DC/territory outlines", flush=True)
    return output, state_outlines


def build_forecasts(db_file):
    """Read the original SQLite CSV/GZIP records; embed all scenarios and dates."""
    conn = sqlite3.connect(f"file:{db_file.resolve().as_posix()}?mode=ro", uri=True)
    try:
        columns = {x[1] for x in conn.execute("PRAGMA table_info(runs)")}
        necessary = {"run_id", "dataset", "forecast_week_end", "snapshot_timestamp",
                     "commit_hash", "refit_schedule", "reentry_rule", "allocation", "payload"}
        if not necessary.issubset(columns):
            raise ValueError(f"Database table 'runs' missing: {necessary - columns}")
        total = conn.execute("SELECT count(*) FROM runs").fetchone()[0]
        if not total:
            raise ValueError("The SQLite database has zero saved runs")
        query = """SELECT run_id,dataset,forecast_week_end,snapshot_timestamp,
                   commit_hash,refit_schedule,reentry_rule,allocation,payload
                   FROM runs ORDER BY run_id"""
        scenarios = []; scenario_ids = {}
        runs = []; fips = None; unique_frames = []; frame_ids = {}; run_frame = {}
        for ix, record in enumerate(conn.execute(query), 1):
            rid, dataset, date, snapshot, commit, schedule, rule, alloc, payload = record
            scenario = (dataset, schedule, rule, alloc)
            if scenario not in scenario_ids:
                scenario_ids[scenario] = len(scenarios)
                scenarios.append(dict(id=scenario_ids[scenario], dataset=dataset,
                                      schedule=schedule, rule=rule, allocation=alloc))
            text = gzip.decompress(payload).decode("utf-8-sig").splitlines()
            if text[0].strip() != "fips,p,eligibility,in_panel":
                raise ValueError(f"Unexpected forecast columns in run {rid}: {text[0]}")
            records = [line.split(",") for line in text[1:] if line.strip()]
            keys = [a[0].zfill(5) for a in records]
            if fips is None:
                fips = sorted(keys)
            elif set(keys) != set(fips):
                raise ValueError(f"County FIPS changed in run {rid}")
            values = {a[0].zfill(5): a for a in records}
            b = bytearray(6*len(fips))
            for k, fid in enumerate(fips):
                _, p, eligible, _inpanel = values[fid]
                probability = float(p) if p else math.nan
                eligibility = float(eligible) if eligible else math.nan
                e = 65535 if not math.isfinite(eligibility) else min(65534,max(0,round(eligibility*65534)))
                struct.pack_into("<fH", b, 6*k, probability, e)
            b = bytes(b)
            if b not in frame_ids:
                frame_ids[b] = len(unique_frames)
                unique_frames.append(b)
            run_frame[str(rid)] = frame_ids[b]
            runs.append(dict(id=rid, sid=scenario_ids[scenario], date=date,
                             snapshot=snapshot, hash=str(commit)[:12]))
            if ix % 500 == 0 or ix == total:
                print(f"Processed {ix}/{total} saved forecasts", flush=True)
        n = len(fips)
        count = len(unique_frames)
        stride = n*count
        packed = bytearray(6*stride)
        for i, frame in enumerate(unique_frames):
            for channel in range(6):
                packed[channel*stride+i*n:channel*stride+(i+1)*n] = frame[channel::6]
        print("Compressing", round(len(packed)/1048576,1), "MiB of unique forecast values",flush=True)
        encoded = base64.b64encode(gzip.compress(packed, compresslevel=COMPRESS_LEVEL,mtime=0)).decode("ascii")
        del packed, unique_frames, frame_ids
        return dict(fips=fips, scenarios=scenarios, runs=runs, runFrame=run_frame,
                    uniqueCount=count), encoded
    finally:
        conn.close()


# Everything between these string literals is the **NEW dashboard's source**.
# Edit as you wish. These are NOT loaded from an existing HTML dashboard.
HTML_STYLE = r"""
:root { --accent:__ACCENT__; --page:__BACKGROUND__; --ink:#15243a; --line:#dce5ef; }
*{box-sizing:border-box} body{margin:0;background:var(--page);color:var(--ink);font-family:Inter,Arial,Helvetica,sans-serif}
header{padding:15px 25px;background:#fff;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:15px;border-bottom:1px solid var(--line)}
header h1{font-size:20px;letter-spacing:-.6px;margin:0}header p{font-size:12px;color:#63748c;margin:4px 0 0;line-height:1.45}
.brand{flex:1 1 330px}.brand .description{max-width:850px;color:#526c80;font-size:12px;line-height:1.5;margin-top:8px}
.header-actions{display:flex;gap:10px;align-items:center;justify-content:flex-end;flex:1 1 500px;flex-wrap:wrap}
button{font-family:inherit} .toggle{border:1px solid #cbd9e8;background:white;padding:10px 12px;border-radius:8px;cursor:pointer;color:#274a68;font-weight:700;font-size:12px;white-space:nowrap}
.toggle[aria-expanded="true"]{background:#e9f4fc;border-color:var(--accent)}
.top-date{display:flex;flex-direction:column;gap:4px;min-width:205px;max-width:260px;flex:1 1 205px}
.top-date small{font-size:10px;text-transform:uppercase;letter-spacing:1.1px;font-weight:750;color:#687f91}
#dateLabel{font-size:26px;letter-spacing:-.8px;line-height:1.12;white-space:nowrap;color:#163a61;font-variant-numeric:tabular-nums}
.top-date input{margin:3px 0 0} .dates-range{display:flex;justify-content:space-between;color:#60748c;font-size:10px}
.controls{display:flex;gap:7px;margin:0}.controls button{border:1px solid #d1ddec;background:#f8fafd;padding:11px 12px;border-radius:8px;cursor:pointer;font-weight:650;color:#33465d;white-space:nowrap}
.controls .play{min-width:97px;background:var(--accent);color:#fff;border-color:var(--accent)}button:hover{filter:brightness(.95)}
header .pill{border:1px solid #cddff1;border-radius:30px;padding:7px 10px;font-size:11px;color:#3e6d88;background:#f0f8ff;white-space:nowrap}
main{display:grid;grid-template-columns:minmax(0,1fr);gap:16px;padding:16px;max-width:1700px;margin:auto;align-items:start}
main.sidebar-open{grid-template-columns:296px minmax(0,1fr)}
aside,.panel{background:#fff;border:1px solid var(--line);border-radius:12px;box-shadow:0 2px 14px #142d4510}
aside{padding:19px;align-self:start;display:none}main.sidebar-open aside{display:block}
h2{font-size:15px;margin:0 0 15px}.eyebrow{font-size:10px;text-transform:uppercase;font-weight:750;letter-spacing:1.1px;color:#7e8fa4;margin:15px 0 7px}
label:not(.inline){display:block;font-size:12px;font-weight:650;margin:12px 0 6px}
select,input[type=range]{width:100%}select{border:1px solid #d2dfed;border-radius:7px;background:white;padding:9px 7px;color:#25394d;font-size:12px}
input[type=range]{accent-color:var(--accent)}.split{display:flex;justify-content:space-between;align-items:center;gap:10px}
.hr{height:1px;background:#ebf0f5;margin:18px 0 13px}.muted{color:#72849b;font-size:12px;line-height:1.5}.minitext{color:#60748c;font-size:11px}
.options{display:flex;align-items:center;gap:12px;margin:12px 0 5px}.inline{font-size:12px;white-space:nowrap}
.summary{background:#eff6fd;border-radius:9px;padding:11px 12px;margin:17px 0 11px;color:#245077;font-size:12px;line-height:1.5}
.download{background:#fff;border:1px solid #cbd9e8;color:var(--accent);padding:11px;border-radius:7px;width:100%;font-weight:700;cursor:pointer}
.panel{padding:17px 18px 10px;min-width:0}.maphead{display:flex;justify-content:space-between;align-items:start;gap:10px}.maphead h2{font-size:20px;letter-spacing:-.45px;margin:3px 0 4px}.maphead p{color:#7b8b9c;font-size:12px;margin:0 0 15px}
.sr-only{position:absolute!important;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
.mapbox{position:relative;overflow:hidden;background:#e8eff4;border-radius:9px;aspect-ratio:1200/790;min-height:370px}
svg{display:block;width:100%;height:100%;touch-action:none}#world{transform-origin:0 0}
.county{stroke:#b9c4cf;stroke-width:.43;stroke-linejoin:round;cursor:crosshair;vector-effect:non-scaling-stroke}
.county:hover{stroke:#243a4c;stroke-width:1.7}
.state-border{fill:none;stroke:#455d73;stroke-width:1.75;stroke-linejoin:round;stroke-linecap:round;pointer-events:none;vector-effect:non-scaling-stroke;opacity:.95}
.inset{fill:#dce6ed;stroke:#c7d5e0;stroke-width:1.5}.regionlabel{font-size:12px;fill:#73889b;font-weight:650;letter-spacing:1px;pointer-events:none}
.legend{position:absolute;bottom:17px;right:18px;background:#fffffff0;backdrop-filter:blur(5px);border:1px solid #dce5ec;border-radius:8px;padding:11px 12px;width:235px;font-size:11px}
.ramp{height:12px;border-radius:4px;margin-top:9px;background:linear-gradient(to right,#f4f7cc,#fee59b,#fab666,#eb775c,#b62858,#5b1469)}
.legendlabels{display:flex;justify-content:space-between;color:#60738a;margin-top:4px}.legendfoot{font-size:10px;color:#617489;margin-top:8px}
.zoom{position:absolute;top:15px;right:14px;display:grid;gap:5px}.zoom button{width:32px;height:32px;border:1px solid #d4e0eb;background:#fff;border-radius:6px;font-size:19px;cursor:pointer}
.tooltip{pointer-events:none;position:absolute;max-width:290px;background:#fff;border:1px solid #d2dce6;padding:9px 11px;border-radius:8px;box-shadow:0 7px 25px #0002;font-size:12px;z-index:5;line-height:1.6}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}.stats>div{background:#f5f8fb;padding:12px;border-radius:8px}
.stats small{display:block;color:#6d8196;font-size:11px;margin-bottom:4px}.stats strong{font-size:17px}.caption{font-size:11px;color:#8290a1;margin:10px 0 4px}
@media(max-width:1160px){main.sidebar-open{grid-template-columns:250px minmax(0,1fr)}.header-actions{justify-content:flex-start}}
@media(max-width:850px){main.sidebar-open{grid-template-columns:1fr}.mapbox{min-height:280px}.brand{flex-basis:100%}}
@media(max-width:520px){main{padding:8px;gap:8px}.panel{padding:10px}.stats{grid-template-columns:repeat(2,1fr)}.legend{right:6px;bottom:7px;width:190px}header{padding:12px}header .pill{display:none}.top-date{flex-basis:100%;max-width:none}.header-actions{gap:8px}#dateLabel{font-size:23px}}
"""

HTML_BODY = r"""
<header>
 <div class="brand"><h1>__TITLE__</h1><p>__SUBTITLE__</p>
 <p class="description">The model estimates each eligible county’s probability of reporting measles during the forecast week using recent reported cases, county population, and modeled population–distance connectivity. Colours show that predicted risk (or the chosen risk ranking); under re-entry rules, renewed county reporting can also be forecast.</p></div>
 <div class="header-actions">
  <button id="settingsToggle" class="toggle" type="button" aria-expanded="false" aria-controls="settingsSidebar">⚙ Show settings</button>
  <div class="top-date"><small>Forecast week ending</small><strong id="dateLabel">—</strong>
    <input id="dateSlider" aria-label="Forecast week" type="range" min="0" max="1" value="0">
    <div class="dates-range"><span id="firstDate">—</span><span id="lastDate">—</span></div>
  </div>
  <div class="controls"><button id="prev" title="Previous week">◀◀</button><button id="play" class="play">▶ Play</button><button id="next" title="Next week">▶▶</button></div>
 </div>
 <div class="pill">● Offline · Share one HTML file</div>
 <span id="status" class="sr-only" role="status" aria-live="polite">Opening forecast data</span>
</header>
<main id="dashboardMain">
<aside id="settingsSidebar" aria-label="Forecast settings" aria-hidden="true" inert>
<h2>Forecast controls</h2>
<div class="eyebrow">Model sensitivity analyses</div>
<label for="dataset">Analysis / dataset</label><select id="dataset"></select>
<label for="schedule">Coefficient refitting</label><select id="schedule"></select>
<label for="rule">Re-entry rule</label><select id="rule"></select>
<label for="allocation">Unknown-county allocation</label><select id="allocation"></select>
<div class="hr"></div>
<label for="metric">Map colours</label><select id="metric">
<option value="adaptive">Event probability · adaptive scale</option>
<option value="fixed">Event probability · fixed 0–10%</option>
<option value="percentile">Risk percentile among eligible counties</option>
<option value="top10">Top 10% of eligible counties</option>
<option value="top25">Top 25% of eligible counties</option>
</select>
<div class="hr"></div>
<div class="options"><label class="inline"><input id="loop" type="checkbox" checked> Loop</label><label class="inline">Speed <select id="speed" style="width:auto"><option value="1600">Slow</option><option value="__PLAY_SPEED__" selected>Normal</option><option value="450">Fast</option></select></label></div>
<label for="snapshot">Saved surveillance snapshot</label><select id="snapshot"></select>
<div class="summary"><strong id="summaryTitle">Preparing data…</strong><div id="summaryText">Loading forecasts from this HTML file.</div></div>
<button class="download" id="csv">↓ Export current forecast CSV</button>
<p class="muted">Predictions are read directly from the model's saved SQLite results. During playback the map stays mounted; only county fills are updated.</p>
</aside>
<section class="panel">
<div class="mapbox" id="mapbox">
<svg id="map" viewBox="0 0 1200 790" aria-label="United States county predictions"><rect width="1200" height="790" fill="#e8eff4"/><g id="world">
<rect class="inset" x="38" y="594" width="305" height="185" rx="10"/><rect class="inset" x="350" y="650" width="205" height="126" rx="10"/>
<g id="counties"></g><g id="stateBoundaries" aria-hidden="true"></g><g class="regionlabel"><text x="50" y="613">ALASKA</text><text x="360" y="669">HAWAII</text></g>
</g></svg>
<div class="zoom"><button id="zoomIn" title="Zoom in">+</button><button id="zoomOut" title="Zoom out">−</button><button id="zoomReset" title="Reset zoom">⌂</button></div><div class="tooltip" id="tooltip" hidden></div>
<div class="legend"><strong id="legendTitle">Prediction probability</strong><div class="ramp" id="legendRamp"></div><div class="legendlabels"><span id="low">Low</span><span id="high">High</span></div><div class="legendfoot">Dark grey: ineligible / previously affected · Pale yellow: 0% or unavailable prediction (display only)</div></div>
</div>
<div class="stats"><div><small>Forecasted counties</small><strong id="statForecast">—</strong></div><div><small>Eligible counties</small><strong id="statEligible">—</strong></div><div><small>Highest event probability</small><strong id="statPeak">—</strong></div><div><small>Forecast week</small><strong id="statDate">—</strong></div></div>
<p class="caption">Zoom with mouse wheel or +/−, drag to pan, and hover over a county for its probability. Forecasts update in place without flashing.</p>
</section>
</main>
"""

HTML_SCRIPT = r"""
'use strict';
const CATALOG=__CATALOG__;
const GEO=__GEOMETRY__;
const STATE_BORDERS=__STATE_BORDERS__;
const $=id=>document.getElementById(id);
const state={sid:null,dateIndex:0,dates:[],run:null,frame:null,playing:false,timer:null,
             colors:[],active:[],panning:false,scale:1,x:0,y:0};
const named={dataset:{reentry_2d:'Two-dimensional allocation × re-entry',rolling_sa:'Unknown-county allocation sensitivity'},
 schedule:{four_week:'Every four weeks',weekly:'Every week'},
 rule:{A_never:'A: No re-entry',B_local4:'B: 4 local quiet weeks',C_local8:'C: 8 local quiet weeks',D_neighborhood4_hops2:'D: neighbourhood re-entry'},
 allocation:{population:'Population',surveillance:'Surveillance',uniform:'Uniform'}};
const fidx=new Map(CATALOG.fips.map((x,i)=>[x,i]));
const nodes=[]; const lookup=[]; const geomNames=[];
const NS='http://www.w3.org/2000/svg';
let rawPromise;
function startMap(){
 const group=$('counties'), fragment=document.createDocumentFragment();
 GEO.forEach((g,i)=>{const node=document.createElementNS(NS,'path');node.setAttribute('d',g[2]);
   node.setAttribute('class','county');node.setAttribute('fill','#d7e1e9');node.dataset.index=i;
   fragment.appendChild(node);nodes.push(node); lookup.push(fidx.get(g[0])); geomNames.push(g[1]);
 });group.appendChild(fragment);
 const borders=$('stateBoundaries'), outline=document.createDocumentFragment();
 for(const entry of STATE_BORDERS){const path=document.createElementNS(NS,'path');
   path.setAttribute('d',entry[1]);path.setAttribute('class','state-border');outline.appendChild(path)}
 borders.appendChild(outline);
 const tip=$('tooltip'); $('mapbox').addEventListener('pointermove', e=>{
   const el=e.target.closest&&e.target.closest('.county');
   if(!el){tip.hidden=true;return;}
   const i=+el.dataset.index;const v=lookup[i];const f=state.frame;
   const p=f&&v!==undefined?f.probs[v]:NaN;
   const elig=f&&v!==undefined?f.eligible[v]:NaN;
   const rank=f&&v!==undefined?f.rank[v]:0;
   tip.innerHTML='<strong>'+geomNames[i].replace(/&/g,'&amp;').replace(/</g,'&lt;')+' County</strong> ('+GEO[i][0]+')'+
      '<div>First-case probability: '+(Number.isFinite(p)?(p*100).toFixed(4)+'%':'Unavailable')+'</div>'+
      '<div>Eligibility: '+(Number.isFinite(elig)?(100*elig).toFixed(1)+'%':'Unavailable')+'</div>'+
      '<div>Risk rank: '+(rank?rank+' / '+f.active.length:'Not ranked')+'</div>';
   tip.hidden=false;let r=$('mapbox').getBoundingClientRect();
   tip.style.left=Math.max(8,Math.min(e.clientX-r.left+16,r.width-290))+'px';
   tip.style.top=Math.max(8,Math.min(e.clientY-r.top+10,r.height-80))+'px';
 }); $('mapbox').addEventListener('pointerleave',()=>{tip.hidden=true});
}
async function packedData(){
 if(!rawPromise)rawPromise=(async()=>{
    if(typeof DecompressionStream==='undefined')throw Error('Requires a current Chrome, Edge, Firefox or Safari browser');
    const text=$('forecastArchive').textContent.trim();const binary=atob(text);
    const buffer=new Uint8Array(binary.length);for(let i=0;i<binary.length;i++)buffer[i]=binary.charCodeAt(i);
    const stream=new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'));
    const decoded=new Uint8Array(await new Response(stream).arrayBuffer());
    if(decoded.length!==6*CATALOG.uniqueCount*CATALOG.fips.length)throw Error('Embedded data size mismatch');
    return decoded;
 })();return rawPromise;
}
function options(select,values,kind,choice){
 const el=$(select);el.replaceChildren();
 for(const x of values){const o=document.createElement('option');o.value=x;o.textContent=named[kind]?.[x]||x;el.appendChild(o)}
 if(values.includes(choice))el.value=choice;
}
function configure(force){
 const curr=CATALOG.scenarios.find(s=>s.id===state.sid)||CATALOG.scenarios[0];
 const pref={dataset:force?$('dataset').value:curr.dataset,schedule:$('schedule').value||curr.schedule,
 rule:$('rule').value||curr.rule,allocation:$('allocation').value||curr.allocation};
 const keys=['dataset','schedule','rule','allocation'];
 if(force)pref[force]=$ (force).value;
 let chosen=CATALOG.scenarios.filter(s=>s.dataset===pref.dataset);
 if(!chosen.length)chosen=CATALOG.scenarios.slice();
 const best=chosen.map(s=>({s,score:keys.reduce((a,k)=>a+(s[k]===pref[k]?1:0),0)})).sort((a,b)=>b.score-a.score)[0].s;
 const datasetValues=[...new Set(CATALOG.scenarios.map(s=>s.dataset))];
 options('dataset',datasetValues,'dataset',best.dataset);
 for(const key of ['schedule','rule','allocation']){
   options(key,[...new Set(CATALOG.scenarios.filter(s=>s.dataset===best.dataset).map(s=>s[key]))],key,best[key]);
 }
 state.sid=best.id;
 const previous=state.dates[state.dateIndex];
 state.dates=[...new Set(CATALOG.runs.filter(r=>r.sid===state.sid).map(r=>r.date))].sort();
 state.dateIndex=previous===undefined ? Math.max(0,state.dates.length-1) : Math.max(0,state.dates.indexOf(previous));
 $('dateSlider').max=state.dates.length-1;$('dateSlider').value=state.dateIndex;
 $('firstDate').textContent=state.dates[0];$('lastDate').textContent=state.dates.at(-1);
 refreshDate();
}
function runsAtDate(){return CATALOG.runs.filter(r=>r.sid===state.sid&&r.date===state.dates[state.dateIndex])
   .sort((a,b)=>a.snapshot.localeCompare(b.snapshot)||a.id-b.id)}
function refreshDate(){
 const all=runsAtDate(),old=$('snapshot').value;
 $('snapshot').replaceChildren();
 const latest=document.createElement('option');latest.value='latest';latest.textContent='Latest available snapshot';$('snapshot').appendChild(latest);
 for(const run of all){const opt=document.createElement('option');opt.value=run.id;
    opt.textContent=run.snapshot+' · '+run.hash; $('snapshot').appendChild(opt)}
 $('snapshot').value=all.some(r=>String(r.id)===old)?old:'latest';
 $('dateSlider').value=state.dateIndex;$('dateLabel').textContent=state.dates[state.dateIndex];
 drawCurrent();
}
function decode(run, data){
 const n=CATALOG.fips.length;const count=CATALOG.uniqueCount;
 const uid=CATALOG.runFrame[String(run.id)];if(uid===undefined)throw Error('Missing saved run '+run.id);
 const p=new Float32Array(n), elig=new Float32Array(n);const view=new DataView(new ArrayBuffer(6));
 // Each frame has 6 transposed byte channels: four float32 bytes + two eligibility bytes.
 for(let i=0;i<n;i++){
   for(let ch=0;ch<6;ch++)view.setUint8(ch,data[ch*count*n+uid*n+i]);
   p[i]=view.getFloat32(0,true);const v=view.getUint16(4,true);
   elig[i]=v===65535?NaN:v/65534;
 }
 const active=[];for(let i=0;i<n;i++)if(Number.isFinite(p[i])&&Number.isFinite(elig[i])&&elig[i]>0)active.push(i);
 active.sort((a,b)=>p[b]-p[a]||CATALOG.fips[a].localeCompare(CATALOG.fips[b]));
 const rank=new Int32Array(n);active.forEach((v,i)=>{rank[v]=i+1});
 const values=active.map(i=>p[i]).sort((a,b)=>a-b);
 const max=values.at(-1)||0;
 const scale=Math.max(values[Math.floor(Math.max(0,values.length-1)*.98)]||0,1e-10);
 return{probs:p,eligible:elig,active,rank,max,scale};
}
const palette=['#f4f7cc','#fee59b','#fab666','#eb775c','#b62858','#5b1469'];
function lerpColor(t){
 t=Math.min(1,Math.max(0,t))*(palette.length-1);const a=Math.floor(t),b=Math.min(a+1,palette.length-1),m=t-a;
 const x=palette[a].slice(1),y=palette[b].slice(1);let r='#';
 for(let j=0;j<6;j+=2){const c=Math.round(parseInt(x.slice(j,j+2),16)*(1-m)+parseInt(y.slice(j,j+2),16)*m);r+=c.toString(16).padStart(2,'0')}
 return r;
}
function color(i,frame,metric){
 // Explicitly ineligible (including counties with earlier cases): STAY dark grey.
 // Do not mistake an ineligible county with a saved probability of zero
 // for a county that has NO matching forecast/rank.
 if(i===undefined)return lerpColor(0); // county polygon has no forecast FIPS
 const p=frame.probs[i],eligible=frame.eligible[i],rank=frame.rank[i];
 if(Number.isFinite(eligible)&&eligible<=0)return '#6d7888';
 // Truly missing or unranked: use the 0% fill only, never change data/ranks.
 if(!Number.isFinite(p)||!Number.isFinite(eligible)||!rank)return lerpColor(0);
 if(metric==='top10')return rank<=Math.ceil(frame.active.length*.1)?'#e46f34':'#f8fafc';
 if(metric==='top25')return rank<=Math.ceil(frame.active.length*.25)?'#e46f34':'#f8fafc';
 if(metric==='percentile')return lerpColor(1-(rank-1)/Math.max(frame.active.length-1,1));
 // lerpColor clamps above 1, so 10%, 20%, etc. are ALWAYS the same
 // maximum colour, independent of the other counties or of the week.
 return lerpColor(p/(metric==='fixed'?.10:frame.scale));
}
function updateLegend(frame){
 const metric=$('metric').value;
 $('legendRamp').style.background=metric.startsWith('top')?'linear-gradient(to right,#f8fafc 50%,#e46f34 50%)':
  'linear-gradient(to right,'+palette.join(',')+')';
 $('legendTitle').textContent=metric.startsWith('top')?'Highest-risk counties':metric==='percentile'?'Eligible-county risk rank':'First-case probability';
 $('low').textContent=metric.startsWith('top')?'Not selected':metric==='fixed'?'0%':'Low';
 $('high').textContent=metric.startsWith('top')?'Selected':metric==='fixed'?'≥10%':metric==='adaptive'?(frame.scale*100).toFixed(2)+'%':'Highest';
}
let generation=0;
async function drawCurrent(){
 const thisTime=++generation;
 const runs=runsAtDate();if(!runs.length)return;
 const run=$('snapshot').value==='latest'?runs.at(-1):runs.find(r=>String(r.id)===$('snapshot').value)||runs.at(-1);
 $('status').textContent='Reading embedded forecasts…';
 try{
  const archive=await packedData();if(thisTime!==generation)return;
  const frame=decode(run,archive); if(thisTime!==generation)return;
  const metric=$('metric').value;
  for(let j=0;j<nodes.length;j++){
   const next=color(lookup[j],frame,metric);
   if(state.colors[j]!==next){nodes[j].setAttribute('fill',next);state.colors[j]=next}
  }
  state.frame=frame;state.run=run;
  $('summaryTitle').textContent=run.date+' · '+frame.active.length.toLocaleString()+' eligible counties';
  $('summaryText').textContent='Saved '+run.snapshot+' · '+run.hash+' · '+state.dates.length+' forecast weeks available';
  $('statForecast').textContent=frame.probs.filter(Number.isFinite).length.toLocaleString();
  $('statEligible').textContent=frame.active.length.toLocaleString();
  $('statPeak').textContent=(frame.max*100).toFixed(3)+'%';$('statDate').textContent=run.date;
  $('status').textContent=(state.playing?'Playing':'Ready')+' · '+(state.dateIndex+1)+' / '+state.dates.length+
    ' weeks · colours update without clearing map';
  updateLegend(frame);
 }catch(e){console.error(e);$('status').textContent='ERROR: '+e.message}
}
function step(direction){let next=state.dateIndex+direction;
 if(next<0||next>=state.dates.length){if(!$('loop').checked){pause();return}next=(next+state.dates.length)%state.dates.length}
 state.dateIndex=next;refreshDate();}
function pause(){state.playing=false;clearInterval(state.timer);state.timer=null;$('play').textContent='▶ Play'}
function play(){if(state.playing){pause();return}state.playing=true;$('play').textContent='Ⅱ Pause';
 state.timer=setInterval(()=>step(1),Math.max(100,+$('speed').value));$('status').textContent='Playing…'}
function initZoom(){
 const world=$('world'),map=$('map');let pos=null;
 function transform(){world.setAttribute('transform',`translate(${state.x} ${state.y}) scale(${state.scale})`)}
 function zoom(factor,x=600,y=395){const next=Math.max(.85,Math.min(16,state.scale*factor));
    const k=next/state.scale;state.x=x-(x-state.x)*k;state.y=y-(y-state.y)*k;state.scale=next;transform()}
 $('zoomIn').onclick=()=>zoom(1.32);$('zoomOut').onclick=()=>zoom(1/1.32);
 $('zoomReset').onclick=()=>{state.x=0;state.y=0;state.scale=1;transform()};
 map.addEventListener('wheel',e=>{e.preventDefault();const r=map.getBoundingClientRect();
   zoom(e.deltaY<0?1.16:1/1.16,(e.clientX-r.left)*1200/r.width,(e.clientY-r.top)*790/r.height)
 },{passive:false});
 map.addEventListener('pointerdown',e=>{pos=[e.clientX,e.clientY,state.x,state.y];map.setPointerCapture(e.pointerId)});
 map.addEventListener('pointermove',e=>{if(!pos)return;const r=map.getBoundingClientRect();
   state.x=pos[2]+(e.clientX-pos[0])*1200/r.width;state.y=pos[3]+(e.clientY-pos[1])*790/r.height;transform()});
 map.addEventListener('pointerup',()=>{pos=null});map.addEventListener('pointercancel',()=>{pos=null});
}
function exportCsv(){
 if(!state.frame||!state.run)return;const f=state.frame;
 const rows=['fips,probability,eligibility,rank'];
 for(let i=0;i<CATALOG.fips.length;i++)rows.push([CATALOG.fips[i],Number.isFinite(f.probs[i])?f.probs[i]:'',
 Number.isFinite(f.eligible[i])?f.eligible[i]:'',f.rank[i]||''].join(','));
 const u=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));const a=document.createElement('a');
 a.href=u;a.download='measles_forecast_'+state.run.date+'.csv';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),2000);
}
function boot(){
 startMap();initZoom();$('metric').value='__INITIAL_METRIC__';
 const wanted={dataset:'__DEFAULT_DATASET__',schedule:'__DEFAULT_REFIT__',
               rule:'__DEFAULT_REENTRY__',allocation:'__DEFAULT_ALLOCATION__'};
 const preferred=CATALOG.scenarios.find(s=>Object.keys(wanted).every(k=>s[k]===wanted[k])) || CATALOG.scenarios[0];
 state.sid=preferred.id;
 configure();
 for(const key of ['dataset','schedule','rule','allocation'])$(key).onchange=()=>configure(key);
 $('metric').onchange=()=>drawCurrent();
 $('dateSlider').oninput=e=>{state.dateIndex=+e.target.value;refreshDate()};
 $('snapshot').onchange=()=>drawCurrent(); $('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
 $('play').onclick=play;$('speed').onchange=()=>{if(state.playing){pause();play()}};
 $('csv').onclick=exportCsv;
 $('settingsToggle').onclick=()=>{
   const opening=!$('dashboardMain').classList.contains('sidebar-open');
   $('dashboardMain').classList.toggle('sidebar-open',opening);
   $('settingsSidebar').toggleAttribute('inert',!opening);
   $('settingsSidebar').setAttribute('aria-hidden',String(!opening));
   $('settingsToggle').setAttribute('aria-expanded',String(opening));
   $('settingsToggle').textContent=opening?'⚙ Hide settings':'⚙ Show settings';
 };
}
try{boot()}catch(e){console.error(e);$('status').textContent='ERROR: '+e.message}
"""


def build():
    db = pick_file(DB_PATH, "map_results.sqlite", "Select forecast database: map_results.sqlite")
    geo = pick_file(COUNTIES_PATH, "counties.geojson", "Select county boundaries: counties.geojson")
    if OUTPUT_PATH:
        output = Path(OUTPUT_PATH).expanduser()
    else:
        output = Path.home() / "Downloads" / "MY_NEW_MEASLES_DASHBOARD_LATEST_DEFAULT.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    print("Using SQLite:", db, flush=True)
    print("Using boundaries:", geo, flush=True)
    geometry, state_borders = project_geometry(geo)
    catalog, archive = build_forecasts(db)
    print("Creating brand-new portable dashboard HTML…", flush=True)
    style = HTML_STYLE.replace("__ACCENT__",PRIMARY_COLOR).replace("__BACKGROUND__",BACKGROUND_COLOR)
    body = (HTML_BODY.replace("__TITLE__", html.escape(TITLE))
            .replace("__SUBTITLE__", html.escape(SUBTITLE)).replace("__PLAY_SPEED__",str(PLAY_SPEED_MS)))
    script = (HTML_SCRIPT.replace("__CATALOG__",json.dumps(catalog,separators=(",",":")))
              .replace("__GEOMETRY__",json.dumps(geometry,separators=(",",":")))
              .replace("__STATE_BORDERS__",json.dumps(state_borders,separators=(",",":")))
              .replace("__INITIAL_METRIC__",INITIAL_METRIC)
              .replace("__DEFAULT_DATASET__",DEFAULT_DATASET)
              .replace("__DEFAULT_REFIT__",DEFAULT_REFIT)
              .replace("__DEFAULT_REENTRY__",DEFAULT_REENTRY_RULE)
              .replace("__DEFAULT_ALLOCATION__",DEFAULT_UNKNOWN_ALLOCATION))
    # Use a script type that prevents accidental execution of the compressed data.
    with output.open("w",encoding="utf-8") as f:
        f.write('<!doctype html><html lang="en"><head><meta charset="utf-8">')
        f.write('<meta name="viewport" content="width=device-width,initial-scale=1">')
        f.write('<title>'+html.escape(TITLE)+'</title><style>'+style+'</style></head><body>')
        f.write(body)
        f.write('<script id="forecastArchive" type="application/octet-stream">'+archive+'</script>')
        f.write('<script>'+script+'</script></body></html>')
    print("SUCCESS — New, standalone HTML:",output,flush=True)
    print("Size:",round(output.stat().st_size/1048576,1),"MiB",flush=True)
    print("Edit THIS Python file and press F5 again to change your dashboard.",flush=True)
    return output


if __name__ == "__main__":
    build()
