#!/usr/bin/env python3
"""Compare the paper's joint ACS/SVI hazard model with ACS/SVI + vaccination.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Reuse the actual source's equations, panel construction, fitting,
# four-week rolling design, recalibration, and ranking code verbatim.
import acs_dgpcs_forward_holdout as original

VAX_PERIODS = ("2018-2019", "2019-2020", "2023-2024", "2024-2025")


def load_vaccination(csv_path: Path, period: str) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(csv_path, low_memory=False)
    required = {"fiptxt", period}
    if not required.issubset(df):
        raise ValueError(f"Vaccination CSV missing columns: {required - set(df.columns)}")
    codes = pd.to_numeric(df["fiptxt"], errors="coerce")
    rates = pd.to_numeric(df[period], errors="coerce")
    valid_fips = codes.notna() & (codes == np.floor(codes)) & codes.between(1001, 99999)
    # Rates are reported as percentages. Outside [0,100] is invalid,
    # not evidence that an individual has >100% vaccine coverage.
    valid_rate = rates.between(0, 100)
    frame = pd.DataFrame({
        "fips": codes.loc[valid_fips].astype(int).astype(str).str.zfill(5),
        "vaccination_coverage": rates.loc[valid_fips].where(valid_rate.loc[valid_fips]) / 100.0,
    })
    # One duplicated county FIPS was found in the supplied file. Do not
    # silently choose one; use the arithmetic mean and expose the audit.
    duplicates = int(frame.fips.duplicated().sum())
    result = frame.groupby("fips", as_index=False).agg(
        vaccination_coverage=("vaccination_coverage", "mean"),
        source_rows=("fips", "size"),
    )
    audit = {
        "period": period,
        "input_rows": len(df),
        "invalid_or_missing_fips_rows": int((~valid_fips).sum()),
        "invalid_or_missing_rate_rows": int((~valid_rate).sum()),
        "duplicated_fips_rows": duplicates,
        "unique_counties_in_csv": len(result),
        "counties_with_usable_rate": int(result.vaccination_coverage.notna().sum()),
    }
    return result, audit


def standardize_vaccination(vax: pd.DataFrame, county_panel: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, dict]:
    joined = county_panel[["fips"]].merge(vax, on="fips", how="left", validate="one_to_one")
    rates = joined.vaccination_coverage.to_numpy(dtype=float)
    missing = ~np.isfinite(rates)
    if missing.all():
        raise ValueError("No vaccination rates matched model county FIPS. Check the CSV FIPS codes.")
    median = float(np.nanmedian(rates))
    filled = rates.copy()
    filled[missing] = median
    lo, hi = np.percentile(filled, [1, 99])
    clipped = np.clip(filled, lo, hi)
    mean, sd = float(clipped.mean()), float(clipped.std(ddof=0))
    if sd < 1e-10:
        raise ValueError("Vaccination rates have zero usable variability.")
    standardized = (clipped - mean) / sd
    joined["vaccination_coverage_standardized"] = standardized
    joined["vaccination_coverage_imputed"] = missing
    audit = {
        "model_panel_counties": len(rates),
        "matched_valid_rate_counties": int((~missing).sum()),
        "missing_rate_counties": int(missing.sum()),
        "missing_rate_percent": float(missing.mean() * 100),
        "observed_mean_coverage_percent": float(np.nanmean(rates) * 100),
        "median_imputation_percent": median * 100,
        "winsor_bounds_percent": [float(lo * 100), float(hi * 100)],
        "standardization_sd_percentage_points": sd * 100,
    }
    return standardized, joined, audit


def load_existing_acs_svi(root: Path, c: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Reuse the exact 13 standardized inputs from the original, successful audit."""
    path = root / "acs_dgpcs_audit" / "ACS_model_covariates_standardized.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing existing ACS/SVI feature cache: {path}\n"
            "Run your ORIGINAL working acs_dgpcs_forward_holdout.py once, or copy "
            "its ACS_model_covariates_standardized.csv into this folder. "
            "No Census API call is attempted by this extension."
        )
    features = pd.read_csv(path, dtype={"fips": str}, low_memory=False)
    if "fips" not in features:
        raise ValueError(f"Cached predictor file has no fips column: {path}")
    features["fips"] = original.fips5(features["fips"])
    if features.fips.duplicated().any():
        raise ValueError(f"Duplicated county FIPS in {path}")
    names = list(original.FEATURE_LABELS) + list(original.SVI_LABELS)
    columns = [name + "_standardized" for name in names]
    absent = [col for col in columns if col not in features]
    if absent:
        raise ValueError(
            "Original saved audit does not contain all 13 ACS/SVI predictors. "
            f"Missing: {absent}. File: {path}"
        )
    joined = c[["fips"]].copy()
    joined["fips"] = original.fips5(joined["fips"])
    joined = joined.merge(features[["fips"] + columns], on="fips", how="left", validate="one_to_one")
    X = joined[columns].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError(
            "Some model counties lack valid saved ACS/SVI features. "
            "Check that the cached predictors came from the same 33-state panel."
        )
    print("Reused existing ACS/SVI predictor cache:", path, flush=True)
    return X, names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--vaccination-csv", default=None,
                        help="Defaults to vaxrates_counties.csv in the project root")
    parser.add_argument("--tag", default="ks_latest")
    parser.add_argument("--vaccination-period", choices=VAX_PERIODS, default="2018-2019")
    parser.add_argument("--allow-postbaseline", action="store_true",
                        help="Permit 2024-2025 coverage for descriptive sensitivity only (temporal leakage).")
    args = parser.parse_args()
    if args.vaccination_period == "2024-2025" and not args.allow_postbaseline:
        parser.error("2024-2025 may leak future information into 2025 forecasts; "
                     "pass --allow-postbaseline for descriptive sensitivity only.")
    if args.vaccination_period in ("2019-2020", "2023-2024"):
        print("NOTE: confirm the release date and missingness for this coverage period ",
              "before claiming real-time validity.", flush=True)

    root = Path(args.project_root).resolve()
    csv = (Path(args.vaccination_csv).resolve() if args.vaccination_csv
           else root / "vaxrates_counties.csv")
    if not csv.exists():
        raise FileNotFoundError(csv)
    out = root / "acs_svi_vaccination_results" / args.vaccination_period
    out.mkdir(parents=True, exist_ok=True)

    c, cw, D, ends = original.load_panel(root, args.tag)
    if cw.shape[1] <= original.HOLD_FIRST:
        raise ValueError("Panel ends before paper's forward holdout (week 45).")

    X_acs_svi, required_names = load_existing_acs_svi(root, c)

    vax, csv_audit = load_vaccination(csv, args.vaccination_period)
    z_vax, merged, model_audit = standardize_vaccination(vax, c)
    X = np.column_stack([X_acs_svi, z_vax])
    if not np.isfinite(X).all():
        raise ValueError("Non-finite predictors after preprocessing.")

    F = original.construct_rows(c, cw, D)
    designs = [
        ("ACS+SVI (13 predictors)", list(range(13))),
        ("ACS+SVI+vaccination (14 predictors)", list(range(14))),
    ]
    results = []
    wk_tables = {}
    probability_table = pd.DataFrame({
        "fips": c.fips.iloc[F["ii"]].to_numpy(),
        "week": F["tt"],
        "week_end": [str(pd.Timestamp(ends[w]).date()) for w in F["tt"]],
        "first_report": F["y"].astype(int),
    })
    for name, indexes in designs:
        print("Fitting", name, "...", flush=True)
        raw = original.rolling_fit(F, X, indexes, name)
        calibrated = original.historical_recalibrate(F, raw)
        label = "baseline" if len(indexes) == 13 else "with_vaccination"
        probability_table[f"{label}_raw"] = raw
        probability_table[f"{label}_calibrated"] = calibrated
        for variant, p in (("raw", raw), ("calibrated", calibrated)):
            ws = original.weekly_hits(F, p)
            if variant == "calibrated":
                wk_tables[name] = ws
            metrics = original.get_metrics(F, p, ws)
            results.append({"model": name, "prediction": variant,
                            "n_covariates": len(indexes), **metrics})
    # Full-period coefficients are descriptive, not forward-valid forecast parameters.
    # Save them to interpret the sign and size of the added vaccination term.
    all_rows = np.arange(len(F["tt"]))
    full_period_coefficients = []
    for name, indexes in designs:
        theta = original.fit_one(all_rows, F, X, indexes)
        for k, variable in enumerate(["log_background", "log_DG", "log_PCS", "population_exponent"]
                                     + required_names + (["vaccination_coverage"] if len(indexes) == 14 else [])):
            full_period_coefficients.append({"model": name, "variable": variable,
                                             "coefficient": float(theta[k])})
    pd.DataFrame(full_period_coefficients).to_csv(out / "full_period_descriptive_coefficients.csv", index=False)
    tab = pd.DataFrame(results)
    base = tab[(tab.model == designs[0][0]) & (tab.prediction == "calibrated")].iloc[0]
    vax_row = tab[(tab.model == designs[1][0]) & (tab.prediction == "calibrated")].iloc[0]
    cis = original.bootstrap_paired_difference(wk_tables[designs[0][0]], wk_tables[designs[1][0]])

if __name__ == "__main__":
    main()
