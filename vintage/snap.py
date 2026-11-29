import pandas as pd, numpy as np, subprocess, io, warnings; warnings.filterwarnings('ignore')
REPO='/home/claude/measles_data'; F='measles_county_all_updates.csv'
c=pd.read_pickle('/home/claude/final/jhu_raw/c.pkl'); ends=pd.read_pickle('/home/claude/final/jhu_raw/ends.pkl'); W=len(ends); idx={f:i for i,f in enumerate(c.fips)}
def widx(d): return int(np.clip(np.ceil(((d-ends[0]).days)/7),0,W-1)) if d>ends[0] else 0
def git(*a): return subprocess.run(['git','-C',REPO]+list(a),capture_output=True,text=True).stdout
cache={}; snaps={}; info=[]
for t in range(1,W+1):
    cut=(ends[t-1]+pd.Timedelta(hours=23,minutes=59)).strftime('%Y-%m-%d %H:%M +0000')
    com=git('rev-list','-1','--before='+cut,'HEAD','--',F).strip()
    if not com: info.append((t,None,None)); continue
    if com not in cache:
        txt=git('show',f'{com}:{F}'); a=pd.read_csv(io.StringIO(txt),parse_dates=['date'])
        a=a[(a.location_id.fillna(0)>=1000)&(a.location_id!=40109)&(a.value>0)].copy(); a['fips']=a.location_id.astype(int).astype(str).str.zfill(5); a=a[a.fips.isin(idx)]
        a['w']=a.date.apply(widx); cw=np.zeros((len(c),W))
        for r in a.itertuples(): cw[idx[r.fips],r.w]+=r.value
        cache[com]=cw
    snaps[t]=cache[com]; info.append((t,com[:8],git('log','-1','--format=%ad','--date=short',com).strip()))
pd.to_pickle(dict(snaps=snaps,info=info),'snaps.pkl')
inf=pd.DataFrame(info,columns=['t','commit','commit_date']); inf['week_end']=[ends[t-1].date() for t in inf.t]; print(inf.dropna().iloc[[0,1,2,-3,-2,-1]]); print('origins with a snapshot',inf.commit.notna().sum(),'distinct commits',len(cache))
