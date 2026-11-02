ACS 2023 5-year estimates are fixed throughout the 2025-2026 forecasts.
Baseline uses DG--PCS locked parameters gamma=1.5, tau=3, a=0.5, rho=100km.
Added predictors multiplicatively scale the full county hazard.
Each model re-fits every 4 weeks on preceding outcome weeks only; same risk sets.
Added ACS coefficients use an L2 penalty (0.5 times sum beta^2).
Covariates median-imputed and z-scored using pre-period static county data.
Primary comparisons use top-10%, top-25% event capture and pooled county-week AUC.
Paired 95% percentile intervals resample entire prediction weeks (2000 replicates).
The joint nine-feature extension can be correlated/unstable; results are exploratory.
Multiple variables were tested: bootstrap intervals are not multiplicity adjusted.
Model selection by inspecting the holdout is exploratory, not an independent test.
2022 CDC SVI themes, if available, are from CDC/ATSDR and not directly from ACS API.
Baseline manuscript audit passed: False.
