import sys, json; from model import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection; from matplotlib.patches import Polygon as MP; from matplotlib.lines import Line2D
from shapely.geometry import shape; from shapely.ops import unary_union
G=json.load(open('/home/claude/resfig/geojson-counties-fips.json')); geo={f['id']:shape(f['geometry']) for f in G['features']}
c=pd.read_pickle(HERE+'ks_latest/c.pkl'); R=pd.read_pickle(HERE+'ks_latest/results.pkl'); V=pd.read_pickle('/home/claude/vintage/vintage_results.pkl')
def polys(g): return list(g.geoms) if g.geom_type=='MultiPolygon' else [g]
stfips={}; 
for f,g in geo.items(): stfips.setdefault(f[:2],[]).append(g)
states={k:unary_union(v) for k,v in stfips.items()}
def draw(ax,flag,prior,events,panel_fips,extent,title):
    inpan=set(panel_fips); fc=[];ec=[]; cols=[]
    for f,g in geo.items():
        for p in polys(g): fc.append(MP(np.array(p.exterior.coords),closed=True))
        k=len(polys(g)); fp=f
        col='#ffffff' if fp in inpan else '#d9d9d9'
        if fp in prior: col='#6b7280'
        if fp in flag: col='#f59e0b'
        cols+= [col]*k
    pc=PatchCollection(fc,facecolor=cols,edgecolor='#c7c7c7',linewidth=0.15); ax.add_collection(pc)
    sc=PatchCollection([MP(np.array(p.exterior.coords),closed=True) for g in states.values() for p in polys(g)],facecolor='none',edgecolor='#374151',linewidth=0.6); ax.add_collection(sc)
    hit=[f for f in events if f in flag]; miss=[f for f in events if f not in flag]
    for lst,mk,col,lab in ((miss,'X','#111827','miss'),(hit,'*','#1d4ed8','hit')):
        xy=np.array([geo[f].centroid.coords[0] for f in lst]) if lst else np.zeros((0,2))
        if len(xy): ax.scatter(xy[:,0],xy[:,1],marker=mk,s=150 if mk=='*' else 55,c=col,edgecolors='white',linewidths=0.8,zorder=5)
    ax.set_xlim(extent[0],extent[1]); ax.set_ylim(extent[2],extent[3]); ax.set_aspect(1.25); ax.axis('off'); ax.set_title(title,fontsize=10,loc='left')
    return len(hit),len(miss)
def info(rows_ii,y,score,fr=0.10):
    k=np.arange(len(rows_ii)); o=np.lexsort((np.random.default_rng(1).random(len(k)),-score)); top=o[:int(np.ceil(fr*len(k)))]
    return set(c.fips.values[rows_ii[top]]), set(c.fips.values[rows_ii[y==1]])
# A: week 11, rolling pooled model trained on weeks <8..<12 data only (final-data panel), all 33 states ranked, zoom on TX/NM/KS
M=Panel.__new__(Panel)
for k in ['tt','ii','y','lab','reg','rnd']: setattr(M,k,R[k])
pA=R['res']['pooled']['cal']['V2']; wA=11; kA=np.where(M.lab&(M.tt==wA))[0]
flagA,evA=info(M.ii[kA],M.y[kA],pA[kA]); cwf=np.load(HERE+'ks_latest/cw.npy'); priorA=set(c.fips.values[(cwf[:,:wA].sum(1)>0)])
# B: snapshot model week 90
Vt=V['V']; wB=90; kB=np.where(Vt['tt']==wB)[0]; pB=V['preds']['V2'][kB]
flagB,evB=info(Vt['ii'][kB],Vt['y'][kB],pB); priorB=set(c.fips.values)-set(c.fips.values[Vt['ii'][kB]])
fig,ax=plt.subplots(1,2,figsize=(15,6.6),gridspec_kw={'width_ratios':[0.9,1.35]})
hA,mA=draw(ax[0],flagA,priorA,evA,c.fips.values,(-109.6,-93.0,25.4,41.2),f'A. Week {wA} (ending Mar 21 2025): West Texas wave, zoomed')
hB,mB=draw(ax[1],flagB,priorB,evB,c.fips.values,(-125,-66.5,24.2,49.6),f'B. Week {wB} (ending Sep 25 2026): real-time snapshot model, 33 states')
leg=[Line2D([],[],marker='s',color='w',markerfacecolor='#f59e0b',markersize=10,label='Flagged: top 10% of at-risk counties'),Line2D([],[],marker='*',color='w',markerfacecolor='#1d4ed8',markersize=15,label='First case reported next week, flagged (hit)'),Line2D([],[],marker='X',color='w',markerfacecolor='#111827',markersize=9,label='First case reported next week, not flagged (miss)'),Line2D([],[],marker='s',color='w',markerfacecolor='#6b7280',markersize=10,label='Already had a case'),Line2D([],[],marker='s',color='w',markerfacecolor='#d9d9d9',markersize=10,label='State not modeled')]
fig.legend(handles=leg,loc='lower center',ncol=5,frameon=False,fontsize=9); plt.tight_layout(rect=(0,0.06,1,1)); plt.savefig('/home/claude/final/fig4_maps.png',dpi=170)
print('A: at risk',len(kA),'flagged',len(flagA),'events',len(evA),'hits',hA,'miss',mA,'| focal events',len([f for f in evA if f[:2] in ('48','35','20')]))
print('B: at risk',len(kB),'flagged',len(flagB),'events',len(evB),'hits',hB,'miss',mB)
print('A events not flagged:',sorted(c.NAME[c.fips.isin([f for f in evA if f not in flagA])].tolist()), 'hits',sorted(c.NAME[c.fips.isin([f for f in evA if f in flagA])].tolist()))
print('B hits',len(evB&flagB))
