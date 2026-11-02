import sys, json; sys.argv=['x']; exec(open('mapfig.py').read().split('fig,ax=plt.subplots')[0])
# national flags in focal states
fo=lambda f: f[:2] in ('48','35','20')
print('national flags',len(flagA),'of which in TX/NM/KS',len([f for f in flagA if fo(f)]))
kf=np.array([i for i in kA if M.reg[i]]); pf=pA[kf]
flagF,evF=info(M.ii[kf],M.y[kf],pf)
print('focal at risk',len(kf),'flagged',len(flagF),'events',len(evF),'hits',len(evF&flagF))
print('hits',sorted(c.NAME[c.fips.isin(evF&flagF)].tolist()),'misses',sorted(c.NAME[c.fips.isin(evF-flagF)].tolist()))
fig,ax=plt.subplots(1,2,figsize=(14,6.2))
def sub(fl,ev,title,ax):
    # restrict colouring to focal states; other states shown as grey "not shown"
    inpan=set(f for f in c.fips.values if fo(f)); prior=set(f for f in priorA if fo(f))
    return draw(ax,{f for f in fl if fo(f)},prior,{f for f in ev if fo(f)},inpan,(-109.3,-93.5,25.6,40.2),title)
h1,m1=sub(flagA,evA,f'Same national ranking, TX/NM/KS only: {len([f for f in flagA if fo(f)])} counties flagged',ax[0])
h2,m2=sub(flagF,evF,f'Ranked within TX/NM/KS only: top 10% = {len(flagF)} of {len(kf)} at-risk counties',ax[1])
leg=[Line2D([],[],marker='s',color='w',markerfacecolor='#f59e0b',markersize=10,label='Flagged (top 10%)'),Line2D([],[],marker='*',color='w',markerfacecolor='#1d4ed8',markersize=15,label='First case next week, flagged (hit)'),Line2D([],[],marker='X',color='w',markerfacecolor='#111827',markersize=9,label='First case next week, not flagged (miss)'),Line2D([],[],marker='s',color='w',markerfacecolor='#6b7280',markersize=10,label='Already had a case'),Line2D([],[],marker='s',color='w',markerfacecolor='#d9d9d9',markersize=10,label='Other states, not shown')]
fig.legend(handles=leg,loc='lower center',ncol=5,frameon=False,fontsize=9); plt.tight_layout(rect=(0,0.06,1,1)); plt.savefig('/home/claude/final/fig4b_focal.png',dpi=160)
print('left hits/miss',h1,m1,'right',h2,m2)
