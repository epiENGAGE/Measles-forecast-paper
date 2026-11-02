# County-level measles first-case early-warning model: analysis package
Data: JHU CSSE measles county data (github.com/CSSEGISandData/measles_data), through 2026-10-02; ACS 5-yr 2020-24 B05001 (non-citizen share); Religion Census 2020 (plain Anabaptist); CDC SVI (population, density, covariates); Census Gazetteer centroids.
Run order: code/panel.py (builds county-week panels; Kansas gap-fill variants) -> run.py <panel> full (tuning on weeks<45, rolling-origin backtests, spatial holdout) -> evalf.py <panel> -> paired.py -> platt.py -> forecast.py -> figs.py; boot_nc.py (non-citizen bootstrap); summ.py (sensitivity table).
Panels: jhu_raw (as published), ks_latest (primary; Kansas fills at latest bound of report window), ks_mid, ks_earliest.
gap_fill/: Kansas reconstruction (xlsx with source links) and CSVs from the attempted fills for MD, IL, MN, OR, NE, NJ, etc. (mostly could not be placed by county; NOT used in the model except Kansas).
Paths in scripts are absolute to the original sandbox (/home/claude/...); edit HERE and input paths to reproduce.
Added later: code/perstate.py (per-state TX/NM/KS table), mapfig.py (fig4_maps: predicted top-10% vs outcome maps), mapfocal.py (fig4b_focal: same restricted to TX/NM/KS), drift.py (parameter drift by origin week and frozen-vs-rolling comparison -> tables/param_drift.csv). Methods_county_level_measles_model.pdf is the methods write-up (sections 1-15).
Note: week 11 (ending Mar 21 2025) is a reporting batch (10 TX counties first appear in JHU on 2025-03-20), so the panel A map reflects that batch.
