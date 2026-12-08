"""Map tract-wise MRI marker differences between mild MLD aged > 2 years and controls.

This script performs a mass-univariate statistical analysis of group differences
in quantitative MRI markers in individual fibre tracts between mild MLD and controls.

Sample
------
Patient sessions from the project-specific sample reference table are classified
at the session level using configurable GMFC and MLD MRI score cutoffs. All
active criteria must be met (inclusive) for a session to be classified as mild.
Only mild patient sessions and healthy controls enter the comparison. Healthy
controls also provide the reference variability for effect size standardisation.

This dedicated sensitivity analysis additionally restricts mild patient sessions
to age at MRI strictly greater than MIN_AGE_THRESHOLD (2.0 years). Controls
remain unrestricted in age. All other analysis settings are unchanged.
Place this script in a dedicated subfolder directly within the main analysis
directory, alongside the other subanalysis folders. Outputs are saved next
to this script; input tables are read from the main analysis directory.

Tract-wise MRI measures are obtained from b_extract_tract_measures.csv.
Clinical and demographic variables are obtained from
a_document_sample_reference.csv.

Statistical models
------------------
For each combination of fibre tract and MRI marker, two nested linear
mixed-effects models are fitted:

    Null model: Marker ~ AgeMRI + (1 | SubjectID)
    Full model: Marker ~ AgeMRI + ComparisonGroup + (1 | SubjectID)

Both models include a subject-specific random intercept to account for
the dependence of repeated MRI sessions within subjects.
Models are fitted using maximum likelihood.

Effect size
-----------
The primary effect size is the age-adjusted group difference divided by
the residual SD from a linear regression of the MRI marker on age in
healthy controls. Healthy controls are the reference group; positive effect
sizes indicate higher marker values in mild MLD.

Optionally, confidence intervals are estimated using subject-level
bootstrap resampling. All included sessions of a sampled subject are retained.
Repeatedly sampled subjects are assigned independent bootstrap identifiers.
Healthy reference variability is re-estimated in each iteration. The control
sample used for standardisation should be the same bootstrap control sample
used in the mixed model.
WARNING: Bootstrapping can take several hours!

Statistical inference
---------------------
A likelihood-ratio test compares the full and null model.
Multiple comparisons are corrected using the Holm-Bonferroni procedure,
separately for each MRI marker across all included fibre tracts.
No correction across MRI markers is applied.

Outputs
-------
- CSV table with one row per tract and MRI marker, containing effect sizes,
  confidence intervals, likelihood-ratio test results, regression coefficients,
  and corrected p-values.
- CSV table documenting the included sessions and group assignments.
- TXT report documenting the sample, age distributions, model specification,
  analysis parameters, and summary of statistical results.
"""

# %%

from pathlib import Path

import numpy as np
import pandas as pd

from mld_mri_stats.config import NOT_AVAILABLE, RNG_SEED
from mld_mri_stats.mixed_models import run_group_comparison
from mld_mri_stats.utils import TRACTS, Cols

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_PATH = Path(__file__)
PROJECT_PATH = SCRIPT_PATH.parent.parent

REFERENCE_PATH = PROJECT_PATH / "a_document_sample_reference.csv"
FEATURES_PATH = PROJECT_PATH / "b_extract_tract_measures.csv"

OUTPUT_PATH = SCRIPT_PATH.with_suffix(".csv")
SAMPLE_PATH = SCRIPT_PATH.with_name(f"{SCRIPT_PATH.stem}_sample.csv")
REPORT_PATH = SCRIPT_PATH.with_name(f"{SCRIPT_PATH.stem}_report.txt")

# Sample and model specification
CONTROL_GROUP = "control"
PATIENT_GROUP = "patient"
MILD = "mild"
SUBJECT = Cols.SUBJECT_ID
MIN_AGE_THRESHOLD = 2.0  # Exclusive minimum age at MRI for patient sessions

# A patient session is classified as mild if its severity scores are less than
# or equal to the specified cutoffs. Set a cutoff to None to ignore that
# criterion. If both cutoffs are specified, both criteria must be fulfilled
# for a session to be classified as mild. All other patient sessions are
# excluded. At least one cutoff must be specified.
GMFC_CUTOFF = 1
MLD_MRI_SCORE_CUTOFF = None

# MRI markers
MARKERS = [
    "FA",
    "MD",
    "AK",
    "MK",
    "RK",
    "NDI",
    "ODI_winsorized",
    "FWF",
    "FOD_integral",
    "FD",
    "FC",
    "FDC",
]


# Bootstrap configuration
N_BOOTSTRAP = 1000  # Set to 0 to disable bootstrapping
CI_LEVEL = 0.95
RANDOM_STATE = RNG_SEED

# Statistical inference (Holm correction is performed in run_group_comparison)
ALPHA = 0.05

# Table identifiers
SESSION_KEYS = [Cols.SUBJECT_ID, Cols.SESSION_ID]


# %%
# =============================================================================
# Load and prepare data
# =============================================================================

reference = pd.read_csv(
    REFERENCE_PATH,
    sep=";",
    na_values=[NOT_AVAILABLE],
    dtype={
        Cols.SUBJECT_ID: str,
        Cols.SESSION_ID: str,
    },
)

features = pd.read_csv(
    FEATURES_PATH,
    sep=";",
    na_values=[NOT_AVAILABLE],
    dtype={
        Cols.SUBJECT_ID: str,
        Cols.SESSION_ID: str,
    },
)

# Select relevant sample
control_mask = reference[Cols.GROUP] == CONTROL_GROUP
patient_mask = reference[Cols.GROUP] == PATIENT_GROUP

reference = reference[control_mask | patient_mask].copy()

# Select mild patient sessions before merging imaging features.
patient_reference = reference[reference[Cols.GROUP] == PATIENT_GROUP].copy()

if GMFC_CUTOFF is None and MLD_MRI_SCORE_CUTOFF is None:
    raise ValueError("At least one severity cutoff must be active.")

mild_mask = pd.Series(True, index=patient_reference.index)

for column, cutoff in [
    (Cols.GMFC, GMFC_CUTOFF),
    (Cols.MLD_MRI_SCORE, MLD_MRI_SCORE_CUTOFF),
]:
    if cutoff is None:
        continue

    patient_reference[column] = pd.to_numeric(patient_reference[column], errors="raise")

    if not np.isfinite(patient_reference[column].to_numpy(dtype=float)).all():
        raise ValueError(f"Missing or non-finite patient severity values in {column}.")

    mild_mask &= patient_reference[column] <= cutoff

reference = pd.concat(
    [reference[reference[Cols.GROUP] == CONTROL_GROUP], patient_reference[mild_mask]],
    ignore_index=True,
)


# Calculate age at MRI in years
for column in [Cols.DOB, Cols.DATE_MRI]:
    reference[column] = pd.to_datetime(
        reference[column].astype(str),
        format="%Y%m%d",
        errors="raise",
    )

reference["AgeMRI"] = (reference[Cols.DATE_MRI] - reference[Cols.DOB]).dt.days / 365.25

# Restrict mild patient sessions by age while retaining all healthy controls.
reference = reference[
    (reference[Cols.GROUP] == CONTROL_GROUP) | (reference["AgeMRI"] > MIN_AGE_THRESHOLD)
].copy()

# Select relevant clinical variables
clinical_columns = SESSION_KEYS + [
    Cols.GROUP,
    Cols.MLD_FORM,
    Cols.GMFC,
    Cols.MLD_MRI_SCORE,
    "AgeMRI",
]
clinical = reference[clinical_columns].copy()

# Select relevant imaging features
features = features[features["Tract"].isin(TRACTS)].copy()

# Merge imaging features with clinical data
df = features.merge(
    clinical,
    on=SESSION_KEYS,
    how="inner",
    validate="many_to_one",
)

# Convert MRI markers to numeric values
for column in MARKERS:
    df[column] = pd.to_numeric(df[column], errors="raise")


# %%
# =============================================================================
# Validate analysis data
# =============================================================================

if reference[SESSION_KEYS].isna().any().any():
    raise ValueError("Missing subject or session identifiers in reference table.")

required_columns = SESSION_KEYS + ["Tract", "AgeMRI"] + MARKERS
missing = df[required_columns].isna().sum()

if missing.any():
    raise ValueError(f"Missing values in analysis data:\n{missing[missing > 0]}")

if not np.isfinite(df[["AgeMRI"] + MARKERS].to_numpy(dtype=float)).all():
    raise ValueError("Non-finite numeric values in analysis data.")

if df.duplicated(SESSION_KEYS + ["Tract"]).any():
    raise ValueError("Duplicate session-tract combinations in analysis data.")

# Verify that every reference session has data for every included tract
expected_sessions = pd.MultiIndex.from_frame(reference[SESSION_KEYS])

for tract in TRACTS:
    tract_sessions = pd.MultiIndex.from_frame(
        df.loc[df["Tract"] == tract, SESSION_KEYS]
    )

    missing_sessions = expected_sessions.difference(tract_sessions)

    if len(missing_sessions) > 0:
        raise ValueError(f"Missing sessions for tract {tract}:\n{missing_sessions}")


# %%
# =============================================================================
# Define comparison groups
# =============================================================================

# The mixed-model helper expects the age column to be named Age.
df = df.rename(columns={"AgeMRI": "Age"})

controls = df[df[Cols.GROUP] == CONTROL_GROUP].copy()
patients = df[df[Cols.GROUP] == PATIENT_GROUP].copy()

mild = patients.copy()

if controls.empty or mild.empty:
    raise ValueError("At least one analysis group is empty.")

# Healthy controls are the reference group.
controls["ComparisonGroup"] = 0
mild["ComparisonGroup"] = 1

comparison = pd.concat([controls, mild], ignore_index=True)

# Document the sample with one row per session
sample_columns = SESSION_KEYS + [
    Cols.GROUP,
    Cols.MLD_FORM,
    Cols.GMFC,
    Cols.MLD_MRI_SCORE,
    "Age",
]

sample = pd.concat(
    [
        controls[sample_columns].assign(AnalysisGroup=CONTROL_GROUP),
        mild[sample_columns].assign(AnalysisGroup=MILD),
    ],
    ignore_index=True,
).drop_duplicates()

sample.to_csv(SAMPLE_PATH, sep=";", index=False, na_rep=NOT_AVAILABLE)

n_models = len(TRACTS) * len(MARKERS)

for group_name, group in sample.groupby("AnalysisGroup", sort=False):
    print(f"{group_name}: {group[SUBJECT].nunique()} subjects, {len(group)} sessions")

print(f"Tracts: {len(TRACTS)}")
print(f"MRI markers: {len(MARKERS)}")
print(f"Model comparisons: {n_models}")
print(f"Bootstrap iterations per comparison: {N_BOOTSTRAP}")


# %%
# =============================================================================
# Statistical mapping
# =============================================================================

results_df = run_group_comparison(
    data=comparison,
    controls=controls,
    tracts=TRACTS,
    markers=MARKERS,
    n_bootstrap=N_BOOTSTRAP,
    ci_level=CI_LEVEL,
    random_state=RANDOM_STATE,
)


# %%
# =============================================================================
# Save statistical results
# =============================================================================

results_df.to_csv(
    OUTPUT_PATH,
    sep=";",
    index=False,
    na_rep=NOT_AVAILABLE,
)


# %%
# =============================================================================
# Generate analysis report
# =============================================================================

summary = []

for marker in MARKERS:
    marker_results = results_df[results_df["Marker"] == marker]

    summary.append(
        {
            "Marker": marker,
            "Median effect size": marker_results["effect_size"].median(),
            "Maximum absolute effect size": marker_results["effect_size"].abs().max(),
            "Significant uncorrected": (marker_results["lrt_pvalue"] < ALPHA).sum(),
            "Significant corrected": (
                marker_results["lrt_pvalue_corrected"] < ALPHA
            ).sum(),
        }
    )

summary_df = pd.DataFrame(summary).set_index("Marker")

with REPORT_PATH.open("w", encoding="utf-8") as file:
    file.write("TRACT-WISE STATISTICAL MAPPING: MILD MLD VS CONTROLS\n")
    file.write("=====================================================\n\n")

    file.write("DATA SOURCES\n")
    file.write("------------\n")
    file.write(f"Sample reference: {REFERENCE_PATH.name}\n")
    file.write(f"Imaging features: {FEATURES_PATH.name}\n\n")

    file.write("SAMPLE\n")
    file.write("------\n")
    file.write("Age at MRI in years; descriptive statistics across sessions.\n")
    file.write("Controls enter the mixed models and provide reference variability.\n\n")

    file.write(f"GMFC cutoff: {GMFC_CUTOFF}\n")
    file.write(f"MLD MRI score cutoff: {MLD_MRI_SCORE_CUTOFF}\n")
    file.write("Mild: all active cutoffs fulfilled (inclusive).\n")
    file.write(
        "Analysis: age-restricted sensitivity analysis of mild MLD vs controls.\n"
    )
    file.write(f"Patient age at MRI: > {MIN_AGE_THRESHOLD} years (session level).\n")
    file.write("Controls: no additional age restriction.\n")
    file.write("All other analysis settings unchanged.\n\n")

    for group_name, group in sample.groupby("AnalysisGroup", sort=False):
        ages = group["Age"]
        file.write(f"Group: {group_name}\n")
        file.write(f"N subjects: {group[SUBJECT].nunique()}\n")
        file.write(f"N sessions: {len(group)}\n")
        file.write(f"Age mean (SD): {ages.mean():.2f} ({ages.std():.2f})\n")
        file.write(f"Age median: {ages.median():.2f}\n")
        file.write(f"Age range: {ages.min():.2f}–{ages.max():.2f}\n\n")

    file.write(f"N tracts: {len(TRACTS)}\n")
    file.write(f"N MRI markers: {len(MARKERS)}\n")
    file.write(f"N model comparisons: {len(results_df)}\n\n")

    file.write("MODEL SPECIFICATION\n")
    file.write("-------------------\n")
    file.write(f"Null model: Marker ~ AgeMRI + (1 | {SUBJECT})\n")
    file.write(f"Full model: Marker ~ AgeMRI + ComparisonGroup + (1 | {SUBJECT})\n")
    file.write("Reference group (0): control\n")
    file.write("Comparison group (1): mild\n")
    file.write("Estimation: maximum likelihood\n")
    file.write("Effect size: group coefficient / age-adjusted healthy residual SD\n")
    file.write("Statistical inference: likelihood-ratio test\n\n")

    file.write("MULTIPLE-COMPARISON CORRECTION\n")
    file.write("------------------------------\n")
    file.write("Correction method: holm\n")
    file.write("Correction family: tracts within each MRI marker\n")
    file.write(f"Tests per family: {len(TRACTS)}\n")
    file.write(f"Alpha: {ALPHA}\n\n")

    file.write("BOOTSTRAPPING\n")
    file.write("-------------\n")
    file.write(f"Iterations per model comparison: {N_BOOTSTRAP}\n")
    file.write(f"Random seed: {RANDOM_STATE}\n")

    if N_BOOTSTRAP > 0:
        file.write("Resampling unit: subject\n")
        file.write(
            "Control resamples should be shared between model and standardisation.\n"
        )
        file.write("CI method: percentile bootstrap\n")
        file.write(f"Confidence level: {CI_LEVEL}\n")
        file.write(
            "Minimum successful bootstrap iterations: "
            f"{results_df['n_bootstrap_success'].min()}\n"
        )
        file.write(
            "Median successful bootstrap iterations: "
            f"{results_df['n_bootstrap_success'].median():.1f}\n"
        )
        file.write(
            "Maximum successful bootstrap iterations: "
            f"{results_df['n_bootstrap_success'].max()}\n"
        )

    file.write("\n")

    file.write("INCLUDED TRACTS\n")
    file.write("---------------\n")
    file.write(", ".join(TRACTS) + "\n\n")

    file.write("INCLUDED MRI MARKERS\n")
    file.write("--------------------\n")
    file.write(", ".join(MARKERS) + "\n\n")

    file.write("SUMMARY OF STATISTICAL RESULTS\n")
    file.write("------------------------------\n")
    file.write(summary_df.to_string(float_format=lambda x: f"{x:.4f}"))
    file.write("\n")

print(f"Statistical results saved to: {OUTPUT_PATH}")
print(f"Sample saved to: {SAMPLE_PATH}")
print(f"Analysis report saved to: {REPORT_PATH}")

# %%
