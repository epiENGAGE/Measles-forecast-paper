import pandas as pd, numpy as np
def build():
    s=pd.read_csv('in/svi_2022_county.csv',dtype={'FIPS':str,'STCNTY':str},low_memory=False)
    s['county']=s.FIPS.str.zfill(5)
    ep=[c for c in s.columns if c.startswith('EP_')]
    s[ep]=s[ep].where(s[ep]>=0)
    g=pd.read_csv('in/gazetteer_counties_2023.csv',dtype={'GEOID':str}); g['county']=g.GEOID.str.zfill(5)
    f=s[['county','ST_ABBR','E_TOTPOP']+ep].merge(g[['county','ALAND_SQMI']],on='county',how='left')
    f['logpop']=np.log(f.E_TOTPOP.clip(lower=1)); f['logdens']=np.log((f.E_TOTPOP/f.ALAND_SQMI).clip(lower=0.1))
    base='/home/claude/US_County_Level_Election_Results_08-24/'
    for yr in (2020,2024):
        e=pd.read_csv(f'{base}{yr}_US_County_Level_Presidential_Results.csv',dtype={'county_fips':str})
        e['county']=e.county_fips.str.zfill(5); f=f.merge(e[['county','per_gop']].rename(columns={'per_gop':f'gop{yr}'}),on='county',how='left')
    f=f.rename(columns={'ST_ABBR':'state'})
    return f, ep+['logpop','logdens','gop2020']
if __name__=='__main__':
    f,x=build(); print(f.shape, f[x].isna().mean().round(3).to_dict()); print(f[['gop2020','gop2024']].describe().round(2))
