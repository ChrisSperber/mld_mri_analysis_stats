"""Explore age-adjusted correlations of cerebral WM diffusion and selected deep GM.

Calculate two pairwise Kendall tau-b correlations between cerebral WM median
FA/FOD integral and the combined relative volume of bilateral thalamus,
putamen and pallidum. Analyse the full patient sample, juvenile and late-infantile
MLD separately, and MRI sessions obtained above 24 months of age.

Age effects are removed by ordinary least-squares regression on centred age
and its square. Age models for the subtype analyses are fitted on the pooled
sample before separating subtypes. For the age-restricted analysis, both the
age models and correlations are fitted exclusively to sessions above the cutoff.

All available sessions contribute to the point estimates. Resample subjects
with replacement, retaining all eligible sessions of each sampled subject;
refit the age models in every bootstrap iteration. Calculate percentile 95%
confidence intervals and approximate two-sided centred-bootstrap p-values.
P-values are uncorrected; all analyses are exploratory.

Output
------
- Markdown report including four correlation tables, sample sizes, confidence intervals, p-values
    and bootstrap counts.
"""

# %%
from pathlib import Path

import numpy as np
import pandas as pd

from mld_mri_stats.config import NOT_AVAILABLE, RNG_SEED
from mld_mri_stats.utils import Cols

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_PATH = SCRIPT_PATH.parent.parent
REFERENCE_PATH = PROJECT_PATH / "a_document_sample_reference.csv"
FEATURES_PATH = PROJECT_PATH / "b_extract_segmentation_measures.csv"
SELECTED_GM_PATH = SCRIPT_PATH.with_name("a_extract_deep_gm_measures.csv")
OUTPUT_PATH = SCRIPT_PATH.with_suffix(".md")

SESSION_KEYS = [Cols.SUBJECT_ID, Cols.SESSION_ID]
WM_REGION = "Cerebral_WM"
VOLUME_REGIONS = {"Thalamus_Putamen_Pallidum_GM": "Selected deep GM"}
VOLUMES = list(VOLUME_REGIONS.values())
DIFFUSION = ["FA", "FOD_integral"]
MARKERS = VOLUMES + DIFFUSION

N_BOOTSTRAP = 5000
CI_LEVEL = 0.95
RANDOM_STATE = RNG_SEED
MIN_AGE = 2.0  # Strictly greater than 24 months, at the imaging session.

ALL = "Full patient sample"
SUBTYPES = {
    "juvenile": "Juvenile MLD",
    "late_infantile": "Late-infantile MLD",
}
AGE_RESTRICTED = f"Age at MRI > {MIN_AGE:g} years"


# %%
def read_table(path: Path) -> pd.DataFrame:
    """Read project CSV and preserve identifiers."""
    return pd.read_csv(
        path,
        sep=";",
        keep_default_na=False,
        na_values=[NOT_AVAILABLE, ""],
        dtype=dict.fromkeys(SESSION_KEYS, str),
    )


def residualise(values: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Remove linear and quadratic age effects separately for each marker."""
    age = age - age.mean()
    design = np.column_stack([np.ones(len(age)), age, age**2])
    residuals = np.full(values.shape, np.nan)

    for i, marker in enumerate(values.T):
        valid = np.isfinite(marker)
        if valid.sum() <= design.shape[1]:
            continue
        x = design[valid]
        y = marker[valid]
        if np.linalg.matrix_rank(x) < x.shape[1] or np.ptp(y) == 0:
            continue
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        residuals[valid, i] = y - x @ beta

    return residuals


def kendall_cross(values: np.ndarray) -> np.ndarray:
    """Return the two signed, pairwise-complete Kendall tau-b coefficients.

    Use the matrix-based calculation from the regional correlation analysis,
    accounting for ties and missing values in the normalisation.
    """
    i, j = np.triu_indices(len(values), k=1)
    differences = values[i] - values[j]
    valid = np.isfinite(differences).astype(float)
    signs = np.nan_to_num(np.sign(differences), nan=0.0)

    numerator = signs.T @ signs
    non_tied = np.abs(signs).T @ valid
    denominator = np.sqrt(non_tied * non_tied.T)
    correlations = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=correlations, where=denominator > 0)

    return correlations[: len(VOLUMES), len(VOLUMES) :].ravel()


def sample_masks(subtypes: np.ndarray, *, include_subtypes: bool) -> dict:
    """Define the pooled sample and, optionally, the two subtype subsets."""
    masks = {ALL: np.ones(len(subtypes), dtype=bool)}
    if include_subtypes:
        masks.update({label: subtypes == key for key, label in SUBTYPES.items()})
    return masks


def analyse(data: pd.DataFrame, rng, *, include_subtypes: bool) -> dict:
    """Calculate pooled/subtype estimates and refit age models per bootstrap."""
    values = data[MARKERS].to_numpy(dtype=float)
    age = data["AgeMRI"].to_numpy(dtype=float)
    subjects = data[Cols.SUBJECT_ID].to_numpy()
    subtypes = data[Cols.MLD_FORM].to_numpy()

    residuals = residualise(values, age)
    masks = sample_masks(subtypes, include_subtypes=include_subtypes)
    n_pairs = len(VOLUMES) * len(DIFFUSION)
    results = {
        label: {
            "observed": kendall_cross(residuals[mask]),
            "n_subjects": len(np.unique(subjects[mask])),
            "n_sessions": int(mask.sum()),
            "bootstrap": np.full((N_BOOTSTRAP, n_pairs), np.nan),
        }
        for label, mask in masks.items()
    }

    subject_rows = [
        np.flatnonzero(subjects == subject) for subject in np.unique(subjects)
    ]
    n_subjects = len(subject_rows)

    for iteration in range(N_BOOTSTRAP):
        sampled = rng.integers(n_subjects, size=n_subjects)
        rows = np.concatenate([subject_rows[k] for k in sampled])

        # Fit age on the pooled resampled observations (or the restricted
        # sample when called for the age sensitivity analysis).
        boot_residuals = residualise(values[rows], age[rows])
        boot_masks = sample_masks(subtypes[rows], include_subtypes=include_subtypes)
        for label, mask in boot_masks.items():
            results[label]["bootstrap"][iteration] = kendall_cross(boot_residuals[mask])

    return results


def bootstrap_summary(observed: float, samples: np.ndarray) -> tuple:
    """Percentile CI and approximate two-sided centred-bootstrap p-value."""
    samples = samples[np.isfinite(samples)]
    n_valid = len(samples)
    if not n_valid or not np.isfinite(observed):
        return np.nan, np.nan, np.nan, n_valid

    alpha = 1 - CI_LEVEL
    lower, upper = np.quantile(samples, [alpha / 2, 1 - alpha / 2])

    # Same centred-bootstrap test as in the regional correlation analysis.
    exceedances = np.count_nonzero(np.abs(samples - observed) >= abs(observed))
    pvalue = (exceedances + 1) / (n_valid + 1)
    return lower, upper, pvalue, n_valid


# %%
# =============================================================================
# Load session-wise imaging and clinical data
# =============================================================================

reference = read_table(REFERENCE_PATH)
features = read_table(FEATURES_PATH)
selected_gm = read_table(SELECTED_GM_PATH)

# The reference already contains patients only.
clinical = reference[SESSION_KEYS + [Cols.DOB, Cols.DATE_MRI, Cols.MLD_FORM]].copy()
for column in [Cols.DOB, Cols.DATE_MRI]:
    clinical[column] = pd.to_datetime(clinical[column].astype(str), format="%Y%m%d")
clinical["AgeMRI"] = (clinical[Cols.DATE_MRI] - clinical[Cols.DOB]).dt.days / 365.25
clinical[Cols.MLD_FORM] = clinical[Cols.MLD_FORM].str.strip().str.lower()

volumes = selected_gm.loc[
    selected_gm["Region"].isin(VOLUME_REGIONS), SESSION_KEYS + ["Region", "Volume_rel"]
].pivot(index=SESSION_KEYS, columns="Region", values="Volume_rel")
volumes = volumes.rename(columns=VOLUME_REGIONS).reset_index()

diffusion = features.loc[features["Region"] == WM_REGION, SESSION_KEYS + DIFFUSION]

data = clinical.merge(volumes, on=SESSION_KEYS, validate="one_to_one")
data = data.merge(diffusion, on=SESSION_KEYS, validate="one_to_one")
data[MARKERS] = data[MARKERS].apply(pd.to_numeric)
data[MARKERS] = data[MARKERS].replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=["AgeMRI"])

# %%
# =============================================================================
# Correlation analyses and subject-level bootstrap
# =============================================================================

rng = np.random.default_rng(RANDOM_STATE)

print("Bootstrapping full sample and MLD subtypes...")
results = analyse(data, rng, include_subtypes=True)

print(f"Bootstrapping age-restricted sample (> {MIN_AGE:g} years)...")
restricted = data.loc[data["AgeMRI"] > MIN_AGE].copy()
results[AGE_RESTRICTED] = analyse(restricted, rng, include_subtypes=False)[ALL]

# %%
# =============================================================================
# Single Markdown report
# =============================================================================

report = [
    "# Correlations of cerebral WM diffusion and selected deep GM relative volume",
    "",
    "Exploratory analysis of MLD patients.",
    "",
    f"- Bootstrap iterations per analysis: {N_BOOTSTRAP}",
    "- Correlations: signed Kendall tau-b, pairwise-complete observations.",
    "- Volume: bilateral thalamus, putamen and pallidum (% of estimated TIV).",
    "- Diffusion: median cerebral WM values.",
    "- Age adjustment: OLS regression on centred age and its square.",
    "- Subtypes: age regression fitted on the pooled sample before separation.",
    f"- Age sensitivity: only sessions above {MIN_AGE:g} years enter any calculation.",
    "- All sessions contribute to the point estimates; resampling is by subject.",
    "- Pooled bootstrap samples are subsequently split by MLD subtype.",
    "- Age models are refitted in every bootstrap iteration.",
    f"- CIs: {100 * CI_LEVEL:g}% bootstrap percentile intervals.",
    "- P-values: approximate two-sided centred-bootstrap tests, uncorrected.",
    "- Undefined bootstrap coefficients are omitted separately for each pair.",
    "",
]

for label, result in results.items():
    report.extend(
        [
            f"## {label}",
            "",
            f"Patients: {result['n_subjects']}; MRI sessions: {result['n_sessions']}.",
            "",
            f"| Volume | Diffusion | Kendall τ-b | {100 * CI_LEVEL:g}% CI | "
            "p (uncorrected) | Valid bootstraps |",
            "|---|---|---:|---|---:|---:|",
        ]
    )

    for i, volume in enumerate(VOLUMES):
        for j, marker in enumerate(DIFFUSION):
            k = i * len(DIFFUSION) + j
            observed = result["observed"][k]
            lower, upper, pvalue, n_valid = bootstrap_summary(
                observed, result["bootstrap"][:, k]
            )
            marker_label = marker.replace("_", " ")
            report.append(
                f"| {volume} | {marker_label} | {observed:.3f} | "
                f"[{lower:.3f}, {upper:.3f}] | {pvalue:.4f} | {n_valid} |"
            )
    report.append("")

OUTPUT_PATH.write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"Saved {OUTPUT_PATH}")

# %%
