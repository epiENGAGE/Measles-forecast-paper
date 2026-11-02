MEASLES FORECAST MAP — SMOOTH PLAYBACK, FIXED 0%-10%+ PROBABILITY COLORS

This builds directly on the previously working original Shiny app (same nationwide
GeoJSON, OpenStreetMap.Mapnik basemap, colors, sidebar, map types, zoom/pan and
timeline). It uses your already-compiled 4,740 SA forecasts in SQLite.

PROBABILITY COLOR SCALE
Weekly event probability colors use the SAME 0%-10% scale for every week:
0% is pale yellow, 10% is dark plum, and EVERY probability above 10%
receives the exact same dark-plum color as 10%. The legend shows 10%+
at its dark end. Hover values and downloads retain actual (uncapped) risk.
Percentile and top-10% modes are unchanged.

THE PERFORMANCE FIX
The earlier SA map called clearShapes() and addPolygons() on EVERY date change,
removing and retransmitting the entire country's geometry and thousands of
labels. That causes all polygons to disappear/reappear and playback to lag.

Here county geometry is installed ONCE when the app starts. On a date, snapshot,
or scenario change, the browser receives only new colors and numeric values,
then calls Leaflet setStyle() on the EXISTING polygons. Labels are updated when
you hover a county. The map and legend stay mounted. The most recent 70 viewed
forecast snapshots are cached in R memory for smooth back-and-forth playback.

INSTALL (Windows):
1. Extract this ZIP into:
       C:/Users/nj7786/Downloads/MeaslesUS/code/
   The new files should be:
       C:/Users/nj7786/Downloads/MeaslesUS/code/measles_map_smooth/app.R
       C:/Users/nj7786/Downloads/MeaslesUS/code/measles_map_smooth/www/heatmap-fast.js
       C:/Users/nj7786/Downloads/MeaslesUS/code/measles_map_smooth/data/counties.geojson
2. Keep your existing compiled database exactly where it is:
       C:/Users/nj7786/Downloads/MeaslesUS/code/data/map_results.sqlite
   DO NOT recompile the forecast results or copy the database into the new app.
3. In RStudio Console:
       shiny::runApp('C:/Users/nj7786/Downloads/MeaslesUS/code/measles_map_smooth')
4. If needed, install packages (once):
       install.packages(c('shiny','bslib','leaflet','sf','DBI','RSQLite','htmlwidgets'))

If your database is somewhere else, set before running:
       Sys.setenv(MEASLES_MAP_DB='C:/actual/path/map_results.sqlite')

INCLUDED MAPS AND RULES
- Both rolling unknown-county allocation SA and 2D allocation/re-entry SA
- Weekly and four-week refitting
- Uniform, population-weighted and surveillance-informed allocation
- All re-entry rules A/B/C/D, where available
- Saved forecast dates and archived surveillance vintages
- Nationwide predicted counties, including those outside the ORIGINAL
  2,153-county training panel; in_panel is NOT used to remove predictions
- Probability, percentile and top-10% map colors and CSV download

NO MODEL REFITTING / NO RAW SA DATA REQUIRED FOR VIEWING.

TESTING DISCLOSURE
The JS color-update logic was exercised in a Node-based test with mocked
Leaflet layers, including frames received before map initialization, two
successive paint operations, static legend, and changing hover information.
The R source was structurally inspected for no clearShapes and exactly one
addPolygons call. Full runtime R Shiny testing is unavailable in this
container because R is not installed. Verify behavior by running in RStudio.
