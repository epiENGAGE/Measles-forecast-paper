EXPLORATORY HOSPITAL-BED CAPACITY BENCHMARK (NOT DESTINATION MODEL)
====================================================================
Hospital source: C:\Users\nj7786\Downloads\MeaslesUS\hospital_bed_audit\hifld_hospitals_raw.csv
Hospital provider: HIFLD if using HIFLD source; verify local CSV provenance.
Hospital facility restriction: acute_and_critical (when TYPE exists).
Original panel: ks_latest
Forecast scenario: reentry_2d/four_week/A_never/population
Genuine snapshots only: YES
Pre-target-week only: True
First-case outcomes: original saved county-week panel.
Evaluation: original weeks 45-91 intersected with snapshot forecasts.
Forecast weeks selected: 36. Matched weeks: 36
No new measles model fitted. Bed count & bed density are simple static rankings.
Not a reproduction of old hospital-bed destination-weight sensitivity.
No observed origin-destination hospital visits; hospital beds are NOT patient travel.
AUC is based on archived forecasts, not directly comparable to manuscript retrospective AUC.
Rank threshold is calculated within each week on the SAME eligible counties for all 3 rankings.
Unknown/negative HIFLD BEDS values are excluded (not treated as zero).
Counties absent from the hospital registry have 0 LISTED beds, not verified zero capacity.

                     ranking  weeks  county_weeks  events   AUC  top10_pct  top25_pct
       Saved DG-PCS forecast     36         66472     150 0.846     56.667     78.000
Listed hospital beds (count)     36         66472     150 0.654     23.333     52.667
        Listed beds per 100k     36         66472     150 0.510      3.333     17.333

PAIRED CAPTURE DIFFERENCE (hospital rank minus saved model; 95% week-bootstrap CI):
                                       contrast metric  difference_pp  lower_95_pp  upper_95_pp
Listed hospital beds (count) minus saved DG-PCS  top10         -33.33       -42.35       -22.43
Listed hospital beds (count) minus saved DG-PCS  top25         -25.33       -31.43       -17.39
        Listed beds per 100k minus saved DG-PCS  top10         -53.33       -60.84       -45.45
        Listed beds per 100k minus saved DG-PCS  top25         -60.67       -68.61       -51.47

INTERPRETATION:
This tests whether local hospital capacity alone is associated with subsequent first reports.
It does NOT test whether capacity-weighted care-seeking destinations improve spatial forecasts.
For a true 3-way hospital-vs-pharmacy-vs-PCS head-to-head, original study inputs and
a matched destination-weighted model implementation are still necessary.
