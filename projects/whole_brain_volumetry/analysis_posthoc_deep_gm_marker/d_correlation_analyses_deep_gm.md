# Correlations of cerebral WM diffusion and selected deep GM relative volume

Exploratory analysis of MLD patients.

- Bootstrap iterations per analysis: 5000
- Correlations: signed Kendall tau-b, pairwise-complete observations.
- Volume: bilateral thalamus, putamen and pallidum (% of estimated TIV).
- Diffusion: median cerebral WM values.
- Age adjustment: OLS regression on centred age and its square.
- Subtypes: age regression fitted on the pooled sample before separation.
- Age sensitivity: only sessions above 2 years enter any calculation.
- All sessions contribute to the point estimates; resampling is by subject.
- Pooled bootstrap samples are subsequently split by MLD subtype.
- Age models are refitted in every bootstrap iteration.
- CIs: 95% bootstrap percentile intervals.
- P-values: approximate two-sided centred-bootstrap tests, uncorrected.
- Undefined bootstrap coefficients are omitted separately for each pair.

## Full patient sample

Patients: 36; MRI sessions: 66.

| Volume | Diffusion | Kendall τ-b | 95% CI | p (uncorrected) | Valid bootstraps |
|---|---|---:|---|---:|---:|
| Selected deep GM | FA | 0.647 | [0.460, 0.740] | 0.0002 | 5000 |
| Selected deep GM | FOD integral | 0.570 | [0.359, 0.720] | 0.0002 | 5000 |

## Juvenile MLD

Patients: 23; MRI sessions: 52.

| Volume | Diffusion | Kendall τ-b | 95% CI | p (uncorrected) | Valid bootstraps |
|---|---|---:|---|---:|---:|
| Selected deep GM | FA | 0.653 | [0.400, 0.779] | 0.0002 | 5000 |
| Selected deep GM | FOD integral | 0.560 | [0.265, 0.760] | 0.0006 | 5000 |

## Late-infantile MLD

Patients: 13; MRI sessions: 14.

| Volume | Diffusion | Kendall τ-b | 95% CI | p (uncorrected) | Valid bootstraps |
|---|---|---:|---|---:|---:|
| Selected deep GM | FA | 0.560 | [0.118, 0.874] | 0.0140 | 5000 |
| Selected deep GM | FOD integral | 0.451 | [-0.023, 0.762] | 0.0334 | 5000 |

## Age at MRI > 2 years

Patients: 34; MRI sessions: 59.

| Volume | Diffusion | Kendall τ-b | 95% CI | p (uncorrected) | Valid bootstraps |
|---|---|---:|---|---:|---:|
| Selected deep GM | FA | 0.593 | [0.405, 0.728] | 0.0002 | 5000 |
| Selected deep GM | FOD integral | 0.560 | [0.323, 0.731] | 0.0002 | 5000 |
