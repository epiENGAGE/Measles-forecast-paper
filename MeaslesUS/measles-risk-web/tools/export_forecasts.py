"""Export existing two-phase JHU + latent-allocation replay to a static website.
Run: python tools/export_forecasts.py --root C:/Users/.../MeaslesUS
No model fitting. No new inferred results.
"""
import argparse, csv, json, math, shutil
from pathlib import Path
from datetime import datetime

SCENARIOS = ('original', 'uniform', 'population', 'surveillance')

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def num(v):
    try:
        f=float(v)
        return f if math.isfinite(f) else None
    except (TypeError,ValueError):
        return None

def fips(v):
    if not v: return None
    try: return f'{int(float(v)):05d}'
    except (ValueError,TypeError): return None

def frame_file(src, target, is_sa):
    a=[]
    for r in rows(src):
        key=fips(r.get('fips'))
        if not key: continue
        p=num(r.get('forecast_probability'))
        if p is None: continue
        # original file lists only at-risk counties; absence is not 0 risk.
        rec=[key, p, num(r.get('risk_rank')),
             num(r.get('probability_still_at_risk')) if is_sa else 1.0,
             num(r.get('lower_q05')) if is_sa else None,
             num(r.get('upper_q95')) if is_sa else None,
             1 if str(r.get('panel_status','')).strip()=='excluded_out_of_panel' else 0,
             r.get('county_name') or r.get('county') or '',
             r.get('state') or '']
        a.append(rec)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(a,separators=(',',':'),ensure_ascii=False),encoding='utf-8')
    return len(a)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True,help='MeaslesUS folder')
    ap.add_argument('--site',default=str(Path(__file__).resolve().parents[1]/'site'))
    args=ap.parse_args()
    root=Path(args.root); site=Path(args.site)
    replay=root/'jhu_commit_replay_v2'; sa=root/'latent_county_sa'
    manifest=replay/'all_timeline_summary.csv'
    if not manifest.is_file(): manifest=replay/'all_commit_summary.csv'
    if not manifest.is_file(): raise FileNotFoundError(f'Cannot find JHU replay manifest under {replay}')
    entries=rows(manifest)
    if not entries: raise ValueError('Manifest is empty')
    timeline=[]; counters={s:0 for s in SCENARIOS}
    for row in sorted(entries,key=lambda r:(r.get('snapshot_timestamp',''),r.get('commit_hash',''))):
        hash_=str(row.get('commit_hash') or '').strip()
        if not hash_:continue
        folder=Path(row.get('folder',''))
        if not folder.is_absolute(): folder=replay/folder if str(folder) not in ('','.','nan') else replay/(row.get('snapshot_timestamp','')[:10]+'_'+hash_[:12])
        original=folder/'county_forecasts.csv'
        if not original.is_file():
            print('Skip missing baseline:',original);continue
        phase=row.get('phase') or 'actual_jhu_commit'
        idx=len(timeline)
        entry={'index':idx, 'timestamp':row.get('snapshot_timestamp',''),
            'forecastWeek':row.get('forecast_week_end',''),
            'phase':phase,'commit':hash_, 'scenarios':{}}
        sa_folder=hash_ if hash_.startswith('simulated_precommit_') else hash_[:12]
        for scenario in SCENARIOS:
            source=original if scenario=='original' else sa/sa_folder/scenario/'county_forecasts.csv'
            if not source.is_file():continue
            rel=f'data/frames/{idx:04d}_{scenario}.json'
            n=frame_file(source,site/rel,scenario!='original')
            if n:
                entry['scenarios'][scenario]={'file':rel,'rows':n}
                counters[scenario]+=1
        timeline.append(entry)
    if not timeline:raise ValueError('No forecast data exported. Check replay outputs.')
    (site/'data'/'timeline.json').write_text(json.dumps({'schema':1,'columns':['fips','p','rank','atRisk','q05','q95','excluded','county','state'],'frames':timeline},ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    shape=site/'data'/'counties.geojson'
    if not shape.exists():raise FileNotFoundError('Missing bundled county geometry')
    print('Exported:',len(timeline),'dates; scenario counts:',counters)
    print('Website:',site.resolve())
    print('Preview: cd',site,'&& python -m http.server 8000')

if __name__=='__main__':main()
