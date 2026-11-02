import pandas as pd, numpy as np
rows=[]
for tag in ['jhu_raw','ks_latest','ks_mid','ks_earliest']:
    T=pd.read_csv(f'{tag}/capture_table.csv'); 
    def g(scope,ev,per,mod,col): 
        r=T[(T.scope==scope)&(T['eval']==ev)&(T.period==per)&(T.model==mod)]; return r[col].iloc[0] if len(r) else np.nan
    import pickle; R=pd.read_pickle(f'{tag}/results.pkl'); th=R['full_fit'][('V3','pooled')][1]; thf=R['full_fit'][('V3','focal')][1]
    for mod in ('+ care-seeking flow','+ non-citizen share'):
        rows.append(dict(panel=tag,model=mod,pooled_holdout_AUC=g('pooled','all 33 states','holdout wk45+',mod,'AUC'),pooled_holdout_top10=g('pooled','all 33 states','holdout wk45+',mod,'top10'),pooled_holdout_top25=g('pooled','all 33 states','holdout wk45+',mod,'top25'),
          pooled_val_top10=g('pooled','all 33 states','validation wk8-44',mod,'top10'),pooled_val_top25=g('pooled','all 33 states','validation wk8-44',mod,'top25'),
          focal_val_top10=g('pooled','TX/NM/KS','validation wk8-44',mod,'top10'),focal_val_top25=g('pooled','TX/NM/KS','validation wk8-44',mod,'top25'),focal_val_AUC=g('pooled','TX/NM/KS','validation wk8-44',mod,'AUC'),
          spatial_AUC=g('oor_static','TX/NM/KS','all weeks',mod,'AUC'),spatial_top10=g('oor_static','TX/NM/KS','all weeks',mod,'top10'),spatial_top25=g('oor_static','TX/NM/KS','all weeks',mod,'top25'),
          delta_nc_pooled_per10pp=th[4] if 'non' in mod else np.nan,delta_nc_focal_per10pp=thf[4] if 'non' in mod else np.nan))
S=pd.DataFrame(rows); S.round(3).to_csv('sensitivity_summary.csv',index=False); pd.set_option('display.width',250); print(S.round(2).T.to_string())
