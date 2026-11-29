#!/usr/bin/env python3
"""Exploratory correlation, collinearity and PCA diagnostics for the 13 ACS/SVI features.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

FEATURES = [
    'noncitizen_share', 'poverty_lt150', 'no_high_school', 'age_under18',
    'no_medicaid', 'uninsured', 'below_poverty', 'bachelors', 'snap_households',
    'svi_theme_1', 'svi_theme_2', 'svi_theme_3', 'svi_theme_4',
]
REGIONS = {
    'TX/NM/KS': ('TX', 'NM', 'KS'),
    'West': ('AZ', 'CA', 'CO', 'ID', 'MT', 'NV', 'WA', 'WY'),
    'South': ('AR', 'DE', 'FL', 'GA', 'KY', 'MS', 'NC', 'SC', 'WV'),
    'Midwest': ('IN', 'MI', 'MO', 'ND', 'OH', 'SD', 'WI'),
    'Northeast': ('CT', 'ME', 'NH', 'NY', 'PA', 'RI'),
}
COLORS = {'TX/NM/KS': '#2575AB', 'West': '#D47A27',
          'South': '#168263', 'Midwest': '#BE4A59', 'Northeast': '#7958A7'}


def get_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project-root', type=Path)
    ap.add_argument('--tag', default='ks_latest')
    ap.add_argument('--output', default='acs_svi_correlation_pca_2026')
    ap.add_argument('--threshold', type=float, default=0.75,
                    help='Absolute Pearson correlation threshold for candidate redundancy groups.')
    ap.add_argument('--no-panel', action='store_true',
                    help='Analyze cache alone; skip regional diagnostics if c.pkl unavailable.')
    a = ap.parse_args()
    if not 0.0 < a.threshold < 1.0:
        ap.error('--threshold must be between 0 and 1')
    return a


def locate_root(spec):
    if spec:
        candidates = [spec.expanduser().resolve()]
    else:
        here = Path(__file__).resolve().parent
        candidates = [Path.cwd(), here, here.parent]
    for root in candidates:
        if (root / 'acs_dgpcs_audit' / 'ACS_model_covariates_standardized.csv').is_file():
            return root
    raise FileNotFoundError('Cannot find acs_dgpcs_audit/ACS_model_covariates_standardized.csv. '
                            'Run from project root or supply --project-root PATH.')


def canonical_fips(series):
    s = series.astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    return s.str.zfill(5)


def load_data(root, tag, no_panel):
    cache = root / 'acs_dgpcs_audit' / 'ACS_model_covariates_standardized.csv'
    df = pd.read_csv(cache, dtype={'fips': 'string'})
    columns = [f + '_standardized' for f in FEATURES]
    absent = sorted(set(['fips'] + columns) - set(df.columns))
    if absent:
        raise ValueError(f'Covariate cache missing required columns: {absent}')
    df['fips'] = canonical_fips(df['fips'])
    if df['fips'].isna().any() or df['fips'].duplicated().any():
        raise ValueError('Covariate cache has missing or duplicated county FIPS.')
    values = df[columns].apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(values.to_numpy(float)).all():
        raise ValueError('Cached covariates contain missing / nonfinite values; refusing silent imputation.')
    df = pd.concat([df[['fips']], values], axis=1).rename(columns=dict(zip(columns, FEATURES)))
    panel = root / tag / 'c.pkl'
    if panel.is_file() and not no_panel:
        # This is an existing trusted project-generated pickle; do not load untrusted pickle files.
        c = pd.read_pickle(panel)
        if not {'fips', 'state'} <= set(c.columns):
            raise ValueError('County panel c.pkl must contain fips and state columns.')
        c = c[['fips', 'state']].copy()
        c['fips'] = canonical_fips(c['fips'])
        if c.fips.isna().any() or c.fips.duplicated().any():
            raise ValueError('County panel has missing or duplicate FIPS.')
        merged = c.merge(df, on='fips', how='left', validate='one_to_one', indicator=True)
        if not merged['_merge'].eq('both').all():
            raise ValueError(f'{(~merged["_merge"].eq("both")).sum()} panel counties have no ACS/SVI row.')
        merged.drop(columns='_merge', inplace=True)
        mapping = {s: r for r, states in REGIONS.items() for s in states}
        merged['region'] = merged['state'].map(mapping)
        if merged['region'].isna().any():
            raise ValueError('Unrecognized states in c.pkl; check region mapping.')
        return merged, True, cache
    if not no_panel:
        raise FileNotFoundError(f'Missing {panel}. To analyze cache alone, use --no-panel.')
    df['region'] = 'Unassigned'
    return df, False, cache


def zscore(x):
    x = np.asarray(x, float)
    mu, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    if np.any(sd < 1e-10):
        raise ValueError('One or more features have zero variance in this subset.')
    return (x-mu)/sd


def correlation(x, method):
    if method == 'pearson':
        return np.corrcoef(x, rowvar=False)
    arr = spearmanr(x).statistic
    return np.asarray(arr, float)


def make_pairs(corr, n):
    rows = []
    for i, left in enumerate(FEATURES):
        for j in range(i+1, len(FEATURES)):
            r = float(corr[i,j])
            rows.append({'feature_1':left, 'feature_2':FEATURES[j],
                         'pearson_r':r, 'absolute_r':abs(r), 'counties':n})
    return pd.DataFrame(rows).sort_values('absolute_r', ascending=False)


def vif_from_R(R):
    # VIF is diagonal of inverse correlation matrix. If rank deficient,
    # classic VIF is infinite / undefined; do not disguise this via pinv.
    rank = int(np.linalg.matrix_rank(R, tol=1e-10))
    cond = float(np.linalg.cond(R))
    if rank < len(FEATURES):
        vals = [np.inf] * len(FEATURES)
    else:
        vals = np.diag(np.linalg.inv(R))
    return pd.DataFrame({'feature': FEATURES, 'VIF': vals,
                         'correlation_matrix_rank': rank,
                         'correlation_matrix_condition_number': cond})


def plot_heatmap(corr, title, path, vmin=-1, vmax=1, cmap='RdBu_r'):
    fig, ax = plt.subplots(figsize=(11.3, 9.3), dpi=150)
    image = ax.imshow(corr, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=55, ha='right', fontsize=9)
    ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=9)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            r = corr[i,j]
            ax.text(j,i,f'{r:+.2f}',ha='center',va='center',fontsize=7.4,
                    color='white' if abs(r) > 0.65 else '#181818')
    ax.set_title(title, fontsize=13, pad=12)
    fig.colorbar(image, ax=ax, shrink=.82, label='Correlation')
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def fit_pca(raw, scope, out):
    Z = zscore(raw)
    obj = PCA(n_components=len(FEATURES), svd_solver='full')
    scores = obj.fit_transform(Z)
    ev = obj.explained_variance_ratio_
    variance = pd.DataFrame({
        'scope': scope, 'PC': [f'PC{i+1}' for i in range(len(FEATURES))],
        'eigenvalue': obj.explained_variance_,
        'explained_variance_pct': 100*ev,
        'cumulative_variance_pct': 100*np.cumsum(ev),
    })
    # Component eigenvectors describe how standardized variables combine.
    weights = pd.DataFrame(obj.components_.T, index=FEATURES,
                           columns=[f'PC{i+1}' for i in range(len(FEATURES))])
    # Correlation(variable, PC score), a useful alternative loading convention.
    loading = pd.DataFrame(obj.components_.T * np.sqrt(obj.explained_variance_),
                           index=FEATURES, columns=weights.columns)
    return obj, scores, variance, weights, loading


def plot_scree(variance, path):
    pct = variance.explained_variance_pct.to_numpy()
    csum = variance.cumulative_variance_pct.to_numpy()
    xs = np.arange(1, len(pct)+1)
    fig, ax = plt.subplots(figsize=(9.4, 5.2), dpi=150)
    ax.bar(xs, pct, color='#567A99', alpha=.85, label='Individual PC')
    ax.plot(xs, csum, 'o-', color='#A84D44', label='Cumulative')
    ax.axhline(80, color='gray', ls='--', lw=1, label='80% variance')
    ax.axhline(90, color='#9B9B9B', ls=':', lw=1, label='90% variance')
    ax.set(xlabel='Principal component', ylabel='Variance explained (%)', ylim=(0,104),
           xticks=xs, title='ACS/SVI PCA: variance explained (all counties)')
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def plot_loadings(weights, path, count=5):
    mat = weights.iloc[:,:count].to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.8,7.8), dpi=150)
    maximum = max(0.25, float(np.max(np.abs(mat))))
    im = ax.imshow(mat, cmap='RdBu_r', vmin=-maximum, vmax=maximum, aspect='auto')
    ax.set_xticks(range(count), [f'PC{i+1}' for i in range(count)])
    ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j,i,f'{mat[i,j]:+.2f}',ha='center',va='center',fontsize=8,
                    color='white' if abs(mat[i,j]) > .65*maximum else '#202020')
    ax.set_title('PCA component weights (standardized counties)')
    fig.colorbar(im,ax=ax,shrink=.8,label='Eigenvector coefficient')
    fig.tight_layout(); fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def plot_scores(scores, df, variance, path):
    fig, ax = plt.subplots(figsize=(8.5,6.2), dpi=150)
    if df.region.nunique() == 1:
        ax.scatter(scores[:,0], scores[:,1], s=8, alpha=.28, rasterized=True)
    else:
        for region in REGIONS:
            mask = df.region.eq(region).to_numpy()
            ax.scatter(scores[mask,0], scores[mask,1], label=f'{region} (n={mask.sum()})',
                       s=10, alpha=.36, color=COLORS[region], rasterized=True)
        ax.legend(frameon=False, fontsize=9)
    ax.axhline(0, lw=.6, color='#999999'); ax.axvline(0, lw=.6, color='#999999')
    ax.set_xlabel(f'PC1 ({variance.explained_variance_pct.iloc[0]:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({variance.explained_variance_pct.iloc[1]:.1f}% variance)')
    ax.set_title('County ACS/SVI PCA scores (descriptive; no outcome data)')
    fig.tight_layout(); fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def groups_from_correlation(R, threshold):
    # Hierarchical complete-linkage clustering on 1-|r|. Two features join a
    # group only if every pair within the group clears approximately the threshold.
    dist = np.maximum(0, 1-np.abs(R))
    dist = (dist + dist.T) / 2.0  # remove floating-point asymmetry
    np.fill_diagonal(dist, 0.)
    link = linkage(squareform(dist, checks=True), method='complete')
    clusters = fcluster(link, t=1-threshold, criterion='distance')
    return pd.DataFrame({'feature': FEATURES, 'redundancy_group': clusters})


def main():
    args = get_args()
    root = locate_root(args.project_root)
    out = root / args.output
    out.mkdir(parents=True, exist_ok=True)
    df, has_panel, cache = load_data(root, args.tag, args.no_panel)
    raw = df[FEATURES].to_numpy(float)
    if len(df) < 30:
        raise ValueError('Need >=30 counties.')
    print(f'Loaded {len(df)} unique counties, 13 covariates from {cache}', flush=True)

    descriptive = pd.DataFrame({'feature': FEATURES,
        'counties':len(df), 'mean_cached':raw.mean(0),
        'sd_cached':raw.std(0), 'min_cached':raw.min(0),
        'median_cached':np.median(raw,axis=0), 'max_cached':raw.max(0)})
    descriptive.to_csv(out/'variable_summary.csv',index=False)
    R = correlation(raw,'pearson')
    S = correlation(raw,'spearman')
    pd.DataFrame(R,index=FEATURES,columns=FEATURES).to_csv(out/'pearson_correlation.csv')
    pd.DataFrame(S,index=FEATURES,columns=FEATURES).to_csv(out/'spearman_correlation.csv')
    pairs = make_pairs(R,len(df))
    pairs['spearman_r'] = [S[FEATURES.index(a),FEATURES.index(b)]
                            for a,b in zip(pairs.feature_1,pairs.feature_2)]
    pairs.to_csv(out/'correlation_pairs_ranked.csv',index=False)
    vif = vif_from_R(R)
    vif.to_csv(out/'variance_inflation_factors.csv',index=False)
    groups = groups_from_correlation(R,args.threshold)
    groups.to_csv(out/'candidate_redundancy_groups.csv',index=False)
    plot_heatmap(R,'ACS/SVI Pearson correlations (one row per county)',out/'pearson_heatmap.png')
    plot_heatmap(S,'ACS/SVI Spearman correlations (one row per county)',out/'spearman_heatmap.png')

    pca, scores, variance, weights, loadings = fit_pca(raw,'all_counties',out)
    variance.to_csv(out/'pca_explained_variance.csv',index=False)
    weights.to_csv(out/'pca_component_weights.csv',index_label='feature')
    loadings.to_csv(out/'pca_variable_score_correlations.csv',index_label='feature')
    pd.DataFrame(scores[:,:5], columns=[f'PC{i}' for i in range(1,6)]).assign(
        fips=df.fips.to_numpy(), region=df.region.to_numpy()).to_csv(out/'county_pca_scores.csv',index=False)
    plot_scree(variance,out/'pca_scree_plot.png')
    plot_loadings(weights,out/'pca_component_weights.png')
    plot_scores(scores,df,variance,out/'pca_county_scores_by_region.png')

    excluded_rows=[]; excluded_variance=[]; excluded_vif=[]; excluded_corr=[]
    if has_panel:
        for region in REGIONS:
            allowed = ~df.region.eq(region).to_numpy()
            sub = raw[allowed]
            rr = correlation(sub,'pearson')
            _, _, vv, ww, _ = fit_pca(sub,'excluding_'+region,out)
            # PC signs are arbitrary: align to full-sample loading direction.
            # If components swap under exclusion, compare variance and subspaces,
            # not individual aligned components as if they were identical.
            for pc in range(3):
                cosine = float(np.dot(weights.iloc[:,pc],ww.iloc[:,pc]))
                excluded_rows.append({'excluded_region':region,'PC':f'PC{pc+1}',
                                      'absolute_loading_cosine_similarity':abs(cosine),
                                      'signed_loading_cosine_similarity':cosine,
                                      'n_training_counties':int(allowed.sum())})
            vv['excluded_region']=region
            excluded_variance.append(vv)
            vifs = vif_from_R(rr)
            vifs['excluded_region']=region
            excluded_vif.append(vifs)
            for i, f1 in enumerate(FEATURES):
                for j in range(i+1,len(FEATURES)):
                    excluded_corr.append({'excluded_region':region, 'feature_1':f1,
                                          'feature_2':FEATURES[j], 'train_only_pearson_r':rr[i,j],
                                          'full_sample_pearson_r':R[i,j],
                                          'change_in_r':rr[i,j]-R[i,j],
                                          'n_training_counties':int(allowed.sum())})
        pd.DataFrame(excluded_rows).to_csv(out/'leave_region_out_pca_alignment.csv',index=False)
        pd.concat(excluded_variance,ignore_index=True).to_csv(out/'leave_region_out_pca_variance.csv',index=False)
        pd.concat(excluded_vif,ignore_index=True).to_csv(out/'leave_region_out_vif.csv',index=False)
        pd.DataFrame(excluded_corr).to_csv(out/'leave_region_out_pair_correlations.csv',index=False)
        grouped = df.groupby('region',sort=False)
        group_summary = grouped[FEATURES].agg(['mean','std'])
        group_summary.to_csv(out/'regional_variable_mean_sd.csv')


if __name__ == '__main__':
    main()
