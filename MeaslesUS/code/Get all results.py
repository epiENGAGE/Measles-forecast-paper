from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\nj7786\Downloads\MeaslesUS")
TAG = "ks_latest"

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 75)


def locate(filename):
    """Find outputs in the locations used by the original scripts."""
    candidates = [
        ROOT / TAG / filename,
        ROOT / "tables_plus_full" / filename,
        ROOT / filename,
        ROOT / "tables" / filename,
    ]
    return next((p for p in candidates if p.is_file()), None)


def show(title, filename, columns, group="general"):
    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)

    p = locate(filename)

    if p is None:
        print("MISSING:", filename)
        return False

    print("SOURCE:", p)

    try:
        df = pd.read_csv(p)

        if group == "headline" and "setting" in df:
            mask = df["setting"].astype(str).str.contains(
                r"Nationwide forward holdout|Spatial holdout",
                case=False,
                regex=True,
            )
            df = df.loc[mask]

        elif group == "plus":
            required = {"scope", "period", "eval"}
            if required.issubset(df.columns):
                mask = (
                    (
                        df["scope"].eq("pooled")
                        & df["period"].eq("holdout wk45+")
                        & df["eval"].isin(["all states", "all 33 states"])
                    )
                    |
                    (
                        df["scope"].eq("oor_static")
                        & df["eval"].eq("TX/NM/KS")
                    )
                )
                df = df.loc[mask]

        elif group == "pluspair" and "comparison" in df:
            mask = df["comparison"].astype(str).str.contains(
                r"pooled holdout|spatial holdout",
                case=False,
                regex=True,
            )
            df = df.loc[mask]

        elif group == "weights" and "validation_AUC" in df:
            df = df.nlargest(1, "validation_AUC")

        available = [c for c in columns if c in df.columns]

        if df.empty:
            print("File found, but no matching evaluation rows.")

        elif available:
            print(
                df[available]
                .round(3)
                .to_string(index=False)
            )

        else:
            print("Available columns:", list(df.columns))
            print(df.head(15).to_string(index=False))

        return True

    except Exception as e:
        print("ERROR:", type(e).__name__, str(e))
        return False


MAIN = [
    "setting", "model", "events", "AUC",
    "top10", "top10_lo", "top10_hi",
    "top25", "top25_lo", "top25_hi",
]

PAIRED = [
    "setting", "method", "reference", "metric",
    "diff", "lo", "hi", "P_method_better",
]


print("\nEXTRACTING SAVED MODEL RESULTS")
print("Project:", ROOT)
print("No models will be refitted.")


# ============================================================
# 1. REGRESSION AND MACHINE-LEARNING ESTIMATORS
# ============================================================

show(
    "1A. CLOGLOG, LOGISTIC, FIRTH, ELASTIC NET AND GAM",
    "estimator_compare_mg_pcs_table.csv",
    MAIN,
    "headline",
)

show(
    "1B. PAIRED COMPARISONS AGAINST THE HAZARD MODEL",
    "estimator_compare_mg_pcs_paired_vs_hazard.csv",
    PAIRED,
    "headline",
)


# ============================================================
# 2. GAM + HAZARD ENSEMBLES
# ============================================================

show(
    "2A. GAM-HAZARD ENSEMBLE PERFORMANCE",
    "ensemble_gam_hazard_table.csv",
    MAIN,
    "headline",
)

show(
    "2B. ENSEMBLE PAIRED COMPARISONS",
    "ensemble_gam_hazard_paired_vs_hazard.csv",
    PAIRED,
    "headline",
)

show(
    "2C. DEVELOPMENT-SELECTED ENSEMBLE WEIGHT",
    "ensemble_gam_hazard_weight_scan_validation.csv",
    [
        "hazard_weight",
        "GAM_weight",
        "validation_AUC",
    ],
    "weights",
)


# ============================================================
# 3. NON-CITIZEN, ANABAPTIST, MOBILITY AND SVI VARIANTS
# ============================================================

found_plus = show(
    "3A. V2, V3, V3b ANABAPTIST, V4 MOBILITY, V5 SVI",
    "capture_table_plus.csv",
    [
        "scope", "period", "eval", "model",
        "events", "AUC",
        "top10", "top10_lo", "top10_hi",
        "top25", "top25_lo", "top25_hi",
    ],
    "plus",
)

show(
    "3B. INCREMENTAL MOBILITY AND SVI COMPARISONS",
    "paired_differences_plus.csv",
    [
        "comparison", "a", "b", "metric",
        "diff_pts", "lo", "hi", "P_a_better",
    ],
    "pluspair",
)


# ============================================================
# 4. MOBILITY CONNECTIVITY COMPARISONS
# ============================================================

show(
    "4A. DG/MG AND PCS/PHARMACY MOBILITY MODELS",
    "mobility_2x2_pharmacy_table.csv",
    MAIN,
    "headline",
)

show(
    "4B. MOBILITY PAIRED DIFFERENCES",
    "mobility_2x2_pharmacy_paired.csv",
    [
        "setting", "contrast", "a", "b",
        "metric", "diff", "lo", "hi", "P_a_better",
    ],
    "headline",
)


# ============================================================
# 5. ARCHIVED COMPARISON TABLES
# ============================================================

show(
    "5A. NATIONAL V3b/V4/V5 COMPARISON",
    "section13_all_states_plus.csv",
    [
        "Model",
        "Forward AUC",
        "Forward top 10%",
        "Forward top 25%",
        "Validation top 10%",
        "Validation top 25%",
    ],
)

show(
    "5B. SPATIAL V3b/V4/V5 COMPARISON",
    "section14_TX_NM_KS_plus.csv",
    [
        "Model",
        "Spatial AUC",
        "Spatial top 10%",
        "Spatial top 25%",
    ],
)

show(
    "5C. HISTORICAL HOSPITAL BED / GRADIENT BOOSTING NOTES",
    "section10_side_analyses_original.csv",
    [
        "Analysis",
        "Reported result",
        "Original primary comparator",
        "V4/V5 extension",
    ],
)


# ============================================================
# 6. FALLBACK: RECOVER ANABAPTIST RESULTS FROM SAVED PICKLE
#    ONLY IF capture_table_plus.csv IS MISSING
# ============================================================

if not found_plus:

    print("\n" + "=" * 85)
    print("6. RECOVERING V3b RESULTS FROM SAVED PREDICTIONS")
    print("=" * 85)

    p = locate("results_plus.pkl")

    if p is None:
        print("MISSING: results_plus.pkl")

    else:
        print("SOURCE:", p)

        try:
            from sklearn.metrics import roc_auc_score

            # Only load pickle files produced by your own trusted scripts.
            d = pd.read_pickle(p)

            tt = np.asarray(d["tt"])
            y = np.asarray(d["y"])
            lab = np.asarray(d["lab"])
            reg = np.asarray(d["reg"])
            rnd = np.asarray(d["rnd"])

            holdout = lab & (tt >= 45)
            focal = lab & reg

            names = {
                "V2": "DG+PCS reference",
                "V3": "Non-citizen",
                "V3b": "Non-citizen + Anabaptist",
                "V4": "Mobility extension",
                "V5": "Mobility + SVI",
            }

            output = []

            evaluations = [
                (
                    "National holdout wk45+",
                    d["res"]["pooled"]["cal"],
                    holdout,
                ),
                (
                    "Spatial TX/NM/KS",
                    d["res"]["oor_static"]["raw"],
                    focal,
                ),
            ]

            for setting, scores, mask in evaluations:

                for variant, name in names.items():

                    if variant not in scores:
                        continue

                    score = np.asarray(
                        scores[variant],
                        dtype=float,
                    )

                    eligible = mask & np.isfinite(score)

                    events = 0
                    hits10 = 0
                    hits25 = 0

                    for week in np.unique(tt[eligible]):

                        ix = np.flatnonzero(
                            eligible & (tt == week)
                        )

                        order = np.lexsort(
                            (rnd[ix], -score[ix])
                        )

                        yy = y[ix]
                        n = len(ix)

                        k10 = max(1, int(np.ceil(0.10 * n)))
                        k25 = max(1, int(np.ceil(0.25 * n)))

                        events += int(yy.sum())
                        hits10 += int(
                            yy[order[:k10]].sum()
                        )
                        hits25 += int(
                            yy[order[:k25]].sum()
                        )

                    if np.unique(y[eligible]).size == 2:
                        auc = roc_auc_score(
                            y[eligible],
                            score[eligible],
                        )
                    else:
                        auc = np.nan

                    output.append({
                        "setting": setting,
                        "model": name,
                        "events": events,
                        "top10_hits": hits10,
                        "top10_pct": (
                            100 * hits10 / events
                            if events else np.nan
                        ),
                        "top25_hits": hits25,
                        "top25_pct": (
                            100 * hits25 / events
                            if events else np.nan
                        ),
                        "AUC": auc,
                    })

            print(
                pd.DataFrame(output)
                .round(3)
                .to_string(index=False)
            )

        except Exception as e:
            print(
                "Could not recover saved predictions:",
                type(e).__name__,
                str(e),
            )