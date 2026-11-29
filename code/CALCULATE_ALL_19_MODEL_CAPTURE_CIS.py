# -*- coding: utf-8 -*-
"""All 19 national model capture-rate CIs for manuscript Table 1.
"""
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(r'C:\Users\nj7786\Downloads\MeaslesUS')
N_BOOTSTRAP = 20000
SEED = 20261117
WEEKS = np.arange(45, 92)

BENCHMARKS = [
    ('Population only', 'Population only', 'rank', (190, 59, 102)),
    ('Proximity to recent cases', 'Distance to recent cases', 'rank', (190, 93, 128)),
    ('Distance-weighted exposure (DWE)', 'Distance-gravity', 'cal', (190, 97, 131)),
]
# In the seven-model output, the reference is labelled 'Population-distance (DG+PCS)'.
SEVEN_REFERENCE = 'Population-distance (DG+PCS)'

# Confirmed 16-model calibrated hits from your completed experiment.
EXPECTED_EXTENSIONS = {
    'DG+PCS': (190, 99, 148),
    'DG+PCS + HCS': (190, 99, 148),
    'DG+PCS + MMR': (190, 98, 149),
    'DG+PCS + MMR + HCS': (190, 98, 149),
    'DG+PCS + MCS': (190, 101, 150),
    'DG+PCS + MCS + HCS': (190, 101, 150),
    'DG+PCS + MCS + MMR': (190, 98, 149),
    'DG+PCS + MCS + MMR + HCS': (190, 98, 149),
    'DG+PCS + ACS/SVI': (190, 105, 149),
    'DG+PCS + ACS/SVI + HCS': (190, 105, 149),
    'DG+PCS + ACS/SVI + MMR': (190, 101, 153),
    'DG+PCS + ACS/SVI + MMR + HCS': (190, 101, 153),
    'DG+PCS + ACS/SVI + MCS': (190, 105, 149),
    'DG+PCS + ACS/SVI + MCS + HCS': (190, 105, 149),
    'DG+PCS + ACS/SVI + MCS + MMR': (190, 102, 152),
    'DG+PCS + ACS/SVI + MCS + MMR + HCS': (190, 102, 152),
}


def root_dir():
    candidates = [PROJECT_ROOT, Path.cwd(), Path.cwd().parent]
    if '__file__' in globals():
        candidates.insert(1, Path(__file__).resolve().parent.parent)
    for p in candidates:
        if (p / 'ks_latest').is_dir():
            return p
    raise FileNotFoundError('Cannot find project. Set PROJECT_ROOT at the top of this script.')


def latest(root, pattern):
    paths = sorted((p for p in root.glob(pattern) if p.is_file()),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not paths:
        raise FileNotFoundError(f'Missing {pattern} in {root}. Run previous model comparison scripts first.')
    return paths[0]


def weekly_rows(df, model, scale, label, expected):
    required = {'model', 'scale', 'week', 'eligible', 'events', 'hit10', 'hit25'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'{label}: missing weekly columns {sorted(missing)}')
    mask = (df['model'].eq(model) & df['scale'].eq(scale) &
            pd.to_numeric(df['week'], errors='raise').between(45, 91))
    if 'window' in df.columns:
        mask = mask & df['window'].astype(str).eq('45-91')
    out = df.loc[mask, ['week', 'eligible', 'events', 'hit10', 'hit25']].copy()
    out = out.sort_values('week').reset_index(drop=True)
    if not np.array_equal(out['week'].to_numpy(), WEEKS):
        raise ValueError(f'{label}: expected exactly 47 consecutive weeks 45..91, got {len(out)} rows')
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors='raise').astype(int)
    if (out[['eligible', 'events', 'hit10', 'hit25']] < 0).any().any():
        raise ValueError(f'{label}: invalid negative weekly counts')
    if (out['hit10'] > out['hit25']).any() or (out['hit25'] > out['events']).any():
        raise ValueError(f'{label}: invalid capture counts')
    totals = (int(out.events.sum()), int(out.hit10.sum()), int(out.hit25.sum()))
    if totals != expected:
        raise ValueError(f'STOP: {label}: expected events/top10/top25 {expected}; got {totals}')
    print(f'{label:42s} events/top10/top25: {totals}')
    return out


def capture_ci(hits, events, sampled_weeks):
    denominator = events[sampled_weeks].sum(axis=1)
    if np.any(denominator == 0):
        raise ValueError('A bootstrap replicate contains zero first reports; cannot calculate capture.')
    draws = 100.0 * hits[sampled_weeks].sum(axis=1) / denominator
    return (100.0 * hits.sum() / events.sum(),
            *map(float, np.percentile(draws, [2.5, 97.5])))


def tex_escape(s):
    return s.replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')


def main():
    root = root_dir()
    seven_path = latest(root, 'figure2_seven_models_*/figure2_weekly_hits.csv')
    unified_path = latest(root, 'unified_16_models_*/sixteen_model_weekly_hits.csv')
    seven = pd.read_csv(seven_path)
    unified = pd.read_csv(unified_path)
    seven_summary = pd.read_csv(seven_path.with_name('figure2_seven_model_results.csv'))
    unified_summary = pd.read_csv(unified_path.with_name('sixteen_model_calibrated_summary.csv'))
    if not {'model', 'scale', 'window', 'auc'}.issubset(seven_summary.columns):
        raise ValueError('Seven-model summary is missing model/scale/window/auc columns')
    if not {'model', 'scale', 'auc'}.issubset(unified_summary.columns):
        raise ValueError('16-model summary is missing model/scale/auc columns')
    auc_by_model = {}
    for label, name, scale, _ in BENCHMARKS:
        found = seven_summary.loc[seven_summary['model'].eq(name) & seven_summary['scale'].eq(scale) & seven_summary['window'].astype(str).eq('45-91'), 'auc']
        if len(found) != 1:
            raise ValueError(f'Cannot uniquely retrieve verified AUC for {label}')
        auc_by_model[label] = float(found.iloc[0])
    for label in EXPECTED_EXTENSIONS:
        found = unified_summary.loc[unified_summary['model'].eq(label) & unified_summary['scale'].eq('cal'), 'auc']
        if len(found) != 1:
            raise ValueError(f'Cannot uniquely retrieve verified AUC for {label}')
        auc_by_model[label] = float(found.iloc[0])
    print('BENCHMARK SOURCE:', seven_path)
    print('16-MODEL SOURCE:', unified_path)
    all_models = []
    for label, model, scale, totals in BENCHMARKS:
        all_models.append((label, weekly_rows(seven, model, scale, label, totals)))
    for label, totals in EXPECTED_EXTENSIONS.items():
        all_models.append((label, weekly_rows(unified, label, 'cal', label, totals)))
    if len(all_models) != 19:
        raise RuntimeError('Expected exactly 19 models')
    reference = all_models[0][1]
    for label, row in all_models[1:]:
        for col in ('week', 'eligible', 'events'):
            if not np.array_equal(reference[col].to_numpy(), row[col].to_numpy()):
                raise ValueError(f'STOP: {label} differs from reference in {col}. Cannot combine outputs.')
    # Ensure baseline from the original seven-model run matches the unified run.
    old = weekly_rows(seven, SEVEN_REFERENCE, 'cal', 'Seven-model DG+PCS audit', (190, 99, 148))
    new = dict(all_models)['DG+PCS']
    if not np.array_equal(old['events'].to_numpy(), new['events'].to_numpy()):
        raise ValueError('STOP: seven-model and 16-model baselines use different weekly denominators.')
    print('\nVerified all 19 models use the same 47 weeks, eligible counts, and event totals.')
    samples = np.random.default_rng(SEED).integers(0, len(WEEKS), size=(N_BOOTSTRAP, len(WEEKS)))
    rows = []
    for label, frame in all_models:
        e = frame['events'].to_numpy()
        h10, h25 = frame['hit10'].to_numpy(), frame['hit25'].to_numpy()
        p10, lo10, hi10 = capture_ci(h10, e, samples)
        p25, lo25, hi25 = capture_ci(h25, e, samples)
        rows.append({'model':label, 'events':int(e.sum()), 'hit10':int(h10.sum()),
                     'capture10_pct':p10, 'capture10_CI_low_pct':lo10,
                     'capture10_CI_high_pct':hi10,
                     'hit25':int(h25.sum()), 'capture25_pct':p25,
                     'capture25_CI_low_pct':lo25, 'capture25_CI_high_pct':hi25,
                     'auc':auc_by_model[label], 'n_bootstrap':N_BOOTSTRAP, 'bootstrap_unit':'forecast week'})
        print(f'{label:42s} top10: {int(h10.sum())}/190 {p10:5.1f}% '
              f'[{lo10:5.1f}, {hi10:5.1f}] | top25: {int(h25.sum())}/190 {p25:5.1f}% '
              f'[{lo25:5.1f}, {hi25:5.1f}]')
    out = root / 'table1_capture_CIs_19_models'
    out.mkdir(exist_ok=True)
    csv = out / 'table1_all19_capture_CIs.csv'
    tex = out / 'table1_all19_capture_CIs.tex'
    pd.DataFrame(rows).to_csv(csv, index=False)
    lines = [
        r'\begin{table}[!htbp]',
        r'\centering',
        r'\caption{National forecasting performance during weeks 45--91 (190 first county reports). Values report first reports captured/190, the corresponding percentage, and the 95\% percentile confidence interval from 20,000 forecast-week bootstrap resamples. AUC is calculated from the saved national model-comparison results.}',
        r'\label{tab:model_comparison}',
        r'\scriptsize',
        r'\renewcommand{\arraystretch}{1.12}',
        r'\begin{tabular}{p{4.5cm}lll}',
        r'\toprule',
        r'Model & Highest-risk 10\% (95\% CI) & Highest-risk 25\% (95\% CI) & AUC \\',
        r'\midrule',
    ]
    for i, r in enumerate(rows):
        if i == 3:
            lines += [r'\midrule']
        cell10 = f"{r['hit10']}/190 ({r['capture10_pct']:.1f}\\%; {r['capture10_CI_low_pct']:.1f}--{r['capture10_CI_high_pct']:.1f}\\%)"
        cell25 = f"{r['hit25']}/190 ({r['capture25_pct']:.1f}\\%; {r['capture25_CI_low_pct']:.1f}--{r['capture25_CI_high_pct']:.1f}\\%)"
        lines.append(f"{tex_escape(r['model'])} & {cell10} & {cell25} & {r['auc']:.3f} " + chr(92)*2)
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    tex.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\nSAVED:', csv)
    print('SAVED:', tex)
    print('AUC values were taken from the original verified seven-model and 16-model summaries.')


if __name__ == '__main__':
    main()
