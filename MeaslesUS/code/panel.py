"""Build the county-week panel. make_panel(tag, exclude, fills) -> saves c.pkl, cw.npy, D.npy, ends.pkl in ./<tag>/
fills: DataFrame(fips, date) of reconstructed first-report dates that are EARLIER than the JHU first-named date (one case moved/added)."""
import pandas as pd, numpy as np, os, sys, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
ASOF = pd.Timestamp('2026-10-02')
ROOT = Path(__file__).resolve().parent.parent
HERE = str(ROOT) + os.sep
BAD0=['AL','IA','OK','TN','VA','OR','MN','UT','IL','MA','NE','MD','VT','NJ','LA','HI','DC','AK']
def national():
    p=str(ROOT / 'final' / 'national.pkl')
    if os.path.exists(p): return pd.read_pickle(p)
    cwd=os.getcwd(); os.chdir('/home/claude/model'); sys.path.insert(0,'/home/claude/model')
    from feats import build
    f,X=build(); os.chdir(cwd)
    g=pd.read_csv('/home/claude/model/in/gazetteer_counties_2023.csv',dtype={'GEOID':str}); g.columns=[c.strip() for c in g.columns]; g['fips']=g.GEOID.str.zfill(5)
    nc=pd.read_csv('/home/claude/model/noncitizen_county_acs2024.csv',dtype={'fips':str})
    c=f.rename(columns={'county':'fips'})[['fips','state','E_TOTPOP','logpop','logdens','gop2020','EP_POV150','EP_NOHSDP','EP_AGE17']].merge(g[['fips','NAME','INTPTLAT','INTPTLONG']],on='fips').merge(nc[['fips','nc']],on='fips',how='left')
    pl=pd.read_csv('/home/claude/model/plain_anabaptist_county_2020.csv',dtype={'fips':str}); pl['fips']=pl.fips.str.zfill(5)
    c=c.merge(pl[['fips','plain_per1000']],on='fips',how='left'); c['plain']=c.plain_per1000.fillna(0)
    c['gop2020']=c.gop2020.fillna(c.gop2020.median()); c['nc']=c.nc.fillna(c.nc.median()); c.to_pickle(p); return c
def make_panel(tag,exclude=BAD0,fills=None):
    c=national(); c=c[~c.state.isin(exclude)].reset_index(drop=True)
    a=pd.read_csv(ROOT / 'measles_data' / 'measles_county_all_updates.csv',parse_dates=['date'])
    a=a[(a.location_id.fillna(0)>=1000)&(a.location_id!=40109)&(a.value>0)]; a['fips']=a.location_id.astype(int).astype(str).str.zfill(5)
    a=a[a.fips.isin(c.fips)&(a.date<=ASOF)]
    start=pd.Timestamp('2025-01-01'); W=int(np.ceil((ASOF-start).days/7)); ends=[ASOF-pd.Timedelta(days=7*(W-1-i)) for i in range(W)]
    def widx(d): return int(np.clip(np.ceil(((d-ends[0]).days)/7),0,W-1)) if d>ends[0] else 0
    a['w']=a.date.apply(widx); idx={f_:i for i,f_ in enumerate(c.fips)}
    cw=np.zeros((len(c),W))
    for r in a.itertuples(): cw[idx[r.fips],r.w]+=r.value
    moved=0
    if fills is not None:
        for r in fills.itertuples():
            if r.fips not in idx: continue
            i=idx[r.fips]; wn=widx(pd.Timestamp(r.date)); nz=np.nonzero(cw[i])[0]
            if len(nz)==0: cw[i,wn]+=1; moved+=1
            elif wn<nz[0]: cw[i,nz[0]]=max(0,cw[i,nz[0]]-1); cw[i,wn]+=1; moved+=1
    lat=np.radians(c.INTPTLAT.values); lon=np.radians(c.INTPTLONG.values)
    h=np.sin((lat[:,None]-lat[None,:])/2)**2+np.cos(lat)[:,None]*np.cos(lat)[None,:]*np.sin((lon[:,None]-lon[None,:])/2)**2
    D=2*6371*np.arcsin(np.sqrt(h)); np.fill_diagonal(D,0.0)
    os.makedirs(HERE+tag,exist_ok=True); c.to_pickle(HERE+tag+'/c.pkl'); np.save(HERE+tag+'/cw.npy',cw); np.save(HERE+tag+'/D.npy',D.astype(np.float32)); pd.to_pickle(ends,HERE+tag+'/ends.pkl')
    print(tag,'counties',len(c),'states',c.state.nunique(),'weeks',W,'counties w/ case',(cw.sum(1)>0).sum(),'cases',int(cw.sum()),'fills applied',moved)
    return c
def ks_fills(mode):
    c=national(); k=c[c.state=='KS'].copy(); k['n']=k.NAME.str.replace(' County','')
    win={'Stevens':('2025-03-13','2025-03-13'),'Morton':('2025-03-14','2025-03-21'),'Grant':('2025-03-14','2025-03-21'),'Gray':('2025-03-22','2025-03-26'),'Haskell':('2025-03-22','2025-03-26'),'Kiowa':('2025-03-22','2025-03-26'),'Finney':('2025-03-27','2025-04-09'),'Ford':('2025-03-27','2025-04-09'),'Sedgwick':('2025-05-07','2025-05-07'),'Pawnee':('2025-05-24','2025-05-24')}
    out=[]
    for n,(e,l) in win.items():
        e,l=pd.Timestamp(e),pd.Timestamp(l); d={'earliest':e,'latest':l,'mid':e+(l-e)/2}[mode]
        out.append((k[k.n==n].fips.iloc[0],d))
    return pd.DataFrame(out,columns=['fips','date'])
if __name__ == '__main__':
    make_panel('jhu_raw')
    for m in ('mid', 'earliest'):
        make_panel('ks_' + m, fills=ks_fills(m))
