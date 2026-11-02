# Measles Risk Explorer — standalone website

A browser-based, viewer-only version of your R Shiny dashboard. It preserves:

- The simulated pre-archive and actual JHU commit-vintage timeline.
- Original DG–PCS plus Uniform, Population and Surveillance allocation scenarios.
- The fixed nonlinear 0–10%+ probability color bands, plus percentile and uncertainty views.
- A county choropleth that **does not remove/re-add polygons** between frames.
- County tooltips, ranking table, CSV downloads, and methodology/limitations.

**It does not fit a model or expose your Python research scripts.** It displays exactly the precomputed forecasts you export.

## Step 1 — Export your real forecast results (one-time, on your Windows machine)

Unzip this project somewhere convenient. In Jupyter, run:

```python
%run "C:/path/to/measles-risk-web/tools/export_forecasts.py" --root "C:/Users/nj7786/Downloads/MeaslesUS"
```

Or in a terminal:

```bash
python tools/export_forecasts.py --root "C:/Users/nj7786/Downloads/MeaslesUS"
```

The exporter expects:

- `MeaslesUS/jhu_commit_replay_v2/all_timeline_summary.csv` (or `all_commit_summary.csv`)
- The per-vintage `county_forecasts.csv` files under folders referenced by that manifest
- `MeaslesUS/latent_county_sa/<commit-or-simulated-id>/<scenario>/county_forecasts.csv`

It generates `site/data/timeline.json` and one lightweight JSON per available forecast/model/date combination. Missing scenarios are left unavailable, **never fabricated**. It does not rerun your model. On Windows, make sure the `folder` paths in the manifest still point to existing files.

## Step 2 — Preview locally

Run in a terminal from `measles-risk-web/site`:

```bash
python -m http.server 8000
```

Open http://localhost:8000. Do not open `index.html` using a `file://` URL because browsers block fetch() of the local JSON files. The map requires internet to load the MapLibre library from its CDN; the county geometry and forecast data are stored in the site folder.

## Step 3 — Publish a website

Upload the **contents of the `site/` folder** to Cloudflare Pages, Netlify, or another static site host. You can attach a custom domain. You do not need a web server running R or Python. Do not upload the entire research repo or your historical raw case files.

Cloudflare Pages example: create a Pages project and deploy the `site/` directory using Direct Upload, or link a repository containing only `site/`.

## Update the website after new JHU runs

Rerun the exporter after you generate new model results, then redeploy `site/`.

## Important scientific caveats

The pre-archive phase is **pseudo-prospective**, not genuinely archived information. Allocation-sensitivity scenarios use existing fitted coefficients and average forecasts across sampled latent allocations; they are not newly fitted models. Excluded-state county predictions are extrapolations not validated by the original 33-state analysis. The original baseline frames contain only counties still at risk, so panel counties not present are styled as previously reported (consistent with the Shiny dashboard); other counties are gray. This project does not implement the Shiny on-demand Python refitting/upload feature because a static website cannot fit those models.

## Requirements

Python 3.9+ for the exporter, using only the standard library. No npm, Node, R, or Python is needed for visitors. Hosting needs only static files. `MapLibre GL JS` is loaded from unpkg CDN (version pinned in `index.html`).
