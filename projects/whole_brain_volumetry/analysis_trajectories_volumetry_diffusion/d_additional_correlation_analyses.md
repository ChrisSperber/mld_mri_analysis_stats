# Correlations of cerebral WM diffusion and relative volumes

Exploratory analysis of MLD patients.

- Bootstrap iterations per analysis: 5000
- Correlations: signed Kendall tau-b, pairwise-complete observations.
- Volume: percentage of estimated TIV; diffusion: median cerebral WM values.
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
| Deep GM | FA | 0.608 | [0.407, 0.731] | 0.0002 | 5000 |
| Deep GM | FOD integral | 0.534 | [0.309, 0.709] | 0.0002 | 5000 |
| Total GM | FA | 0.662 | [0.509, 0.733] | 0.0002 | 5000 |
| Total GM | FOD integral | 0.600 | [0.448, 0.704] | 0.0002 | 5000 |
| Total CSF | FA | -0.538 | [-0.683, -0.345] | 0.0002 | 5000 |
| Total CSF | FOD integral | -0.560 | [-0.727, -0.351] | 0.0002 | 5000 |

## Juvenile MLD

Patients: 23; MRI sessions: 52.

| Volume | Diffusion | Kendall τ-b | 95% CI | p (uncorrected) | Valid bootstraps |
|---|---|---:|---|---:|---:|
| Deep GM | FA | 0.626 | [0.361, 0.778] | 0.0002 | 5000 |
| Deep GM | FOD integral | 0.544 | [0.235, 0.753] | 0.0006 | 5000 |
| Total GM | FA | 0.652 | [0.456, 0.739] | 0.0002 | 5000 |
| Total GM | FOD integral | 0.543 | [0.337, 0.686] | 0.0002 | 5000 |
| Total CSF | FA | -0.546 | [-0.746, -0.301] | 0.0006 | 5000 |
| Total CSF | FOD integral | -0.540 | [-0.757, -0.277] | 0.0002 | 5000 |

## Late-infantile MLD

Patients: 13; MRI sessions: 14.

| Volume | Diffusion | Kendall τ-b | 95% CI | p (uncorrected) | Valid bootstraps |
|---|---|---:|---|---:|---:|
| Deep GM | FA | 0.560 | [0.143, 0.861] | 0.0100 | 5000 |
| Deep GM | FOD integral | 0.407 | [-0.040, 0.745] | 0.0460 | 5000 |
| Total GM | FA | 0.670 | [0.274, 0.905] | 0.0030 | 5000 |
| Total GM | FOD integral | 0.692 | [0.314, 0.928] | 0.0030 | 5000 |
| Total CSF | FA | -0.319 | [-0.686, 0.097] | 0.1034 | 5000 |
| Total CSF | FOD integral | -0.604 | [-0.977, -0.119] | 0.0098 | 5000 |

## Age at MRI > 2 years

Patients: 34; MRI sessions: 59.

| Volume | Diffusion | Kendall τ-b | 95% CI | p (uncorrected) | Valid bootstraps |
|---|---|---:|---|---:|---:|
| Deep GM | FA | 0.590 | [0.388, 0.732] | 0.0002 | 5000 |
| Deep GM | FOD integral | 0.538 | [0.290, 0.727] | 0.0002 | 5000 |
| Total GM | FA | 0.601 | [0.455, 0.713] | 0.0002 | 5000 |
| Total GM | FOD integral | 0.580 | [0.438, 0.709] | 0.0002 | 5000 |
| Total CSF | FA | -0.551 | [-0.692, -0.356] | 0.0002 | 5000 |
| Total CSF | FOD integral | -0.593 | [-0.745, -0.369] | 0.0002 | 5000 |
