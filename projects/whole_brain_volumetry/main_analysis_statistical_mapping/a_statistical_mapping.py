"""Map associations between segmentation-based MRI markers and motor impairment.

Prerequisites
-------------
Run a_document_sample.py and b_extract_segmentation_measures.py in the parent
project directory (whole_brain_volumetry) before running this script.

Sample and models
-----------------
Only MLD patient sessions are included. For each applicable ROI-marker pair,
fit two nested maximum-likelihood linear mixed models on identical observations:

    Null: GMFC ~ Age_centered + Age_squared + (1 | SubjectID)
    Full: GMFC ~ Age_centered + Age_squared + Marker + (1 | SubjectID)

Age is centred at the mean age across included patient sessions, then squared.
Missing/non-finite observations are excluded separately for each model pair.
Zero regional volumes are valid observations.

Effect size and inference
-------------------------
Incremental Nakagawa-style marginal R² is the primary effect size. Negative
values are retained. Percentile confidence intervals are obtained by resampling
subjects with replacement, retaining all sessions of each sampled subject.
A likelihood-ratio test compares the nested models. Holm correction is applied
separately for each marker, anatomical level (ROI or Metastructure), and
tissue class (GM, WM, CSF or Mixed), not across these families. Global measures
are tested individually without correction. Failed comparisons count towards
their planned correction family. GMFC is treated as continuous.

WARNING: Bootstrapping across all regions may take many hours.

Outputs
-------
- a_statistical_mapping.csv: anatomical metadata, sample sizes, model
  statistics, delta R², bootstrap confidence intervals and corrected p-values.
- a_statistical_mapping_report.txt: analysis settings, sample summary,
  correction families by tissue, individual global results, missing observations
  and model/bootstrap failures.
"""

# %%
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

from mld_mri_stats.config import NOT_AVAILABLE, RNG_SEED
from mld_mri_stats.mixed_models import MixedMarkerResult, fit_marker_mixed_model
from mld_mri_stats.utils import Cols

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_PATH = SCRIPT_PATH.parent.parent
REFERENCE_PATH = PROJECT_PATH / "a_document_sample_reference.csv"
FEATURES_PATH = PROJECT_PATH / "b_extract_segmentation_measures.csv"
OUTPUT_PATH = SCRIPT_PATH.with_suffix(".csv")
REPORT_PATH = SCRIPT_PATH.with_name(f"{SCRIPT_PATH.stem}_report.txt")

GROUP = "patient"
TARGET = Cols.GMFC
SUBJECT = Cols.SUBJECT_ID
COVARIATES = ["Age_centered", "Age_squared"]

MARKERS = ["Volume_rel", "FA", "FOD_integral", "qT1"]
# Applicability follows b_extract_segmentation_measures.py, even for empty ROIs.
MARKER_TISSUES = {
    "Volume_rel": {"GM", "WM", "CSF", "Mixed"},
    "FA": {"WM"},
    "FOD_integral": {"WM"},
    "qT1": {"GM", "WM"},
}
LEVELS = ["ROI", "Metastructure", "Global"]

N_BOOTSTRAP = 1000  # Set to 0 for a run without confidence intervals.
CI_LEVEL = 0.95
RANDOM_STATE = RNG_SEED
ALPHA = 0.05
CORRECTION_METHOD = "holm"

SESSION_KEYS = [Cols.SUBJECT_ID, Cols.SESSION_ID]
REGION_COLUMNS = ["Region", "Region_ID", "Structure", "Tissue", "Hemisphere", "Level"]


# %%
def read_table(path: Path) -> pd.DataFrame:
    """Read project CSV, preserving identifiers and literal hemisphere labels."""
    return pd.read_csv(
        path,
        sep=";",
        keep_default_na=False,
        na_values=[NOT_AVAILABLE, ""],
        dtype=dict.fromkeys(SESSION_KEYS, str),
    )


def fit_comparison(region_data: pd.DataFrame, marker: str) -> dict:
    """Fit one comparison, preserving failed tests for multiplicity correction."""
    columns = [SUBJECT, TARGET, *COVARIATES, marker]
    model_data = region_data[columns].replace([np.inf, -np.inf], np.nan).dropna()
    result = dict.fromkeys(field.name for field in fields(MixedMarkerResult))
    result.update(
        n_subjects=model_data[SUBJECT].nunique(),
        n_sessions=len(model_data),
        n_sessions_excluded=len(region_data) - len(model_data),
        n_bootstrap=N_BOOTSTRAP,
        n_bootstrap_valid=0,
        status="ok",
        error="",
    )
    try:
        if (
            model_data[marker].nunique() < 2  # noqa: PLR2004
            or model_data[TARGET].nunique() < 2  # noqa: PLR2004
        ):
            raise ValueError("Insufficient variation in marker or outcome.")
        if len(model_data) <= len(COVARIATES) + 2 or result["n_subjects"] < 2:  # type: ignore  # noqa: PLR2004
            raise ValueError("Insufficient observations for model fitting.")
        if result["n_subjects"] == len(model_data):
            raise ValueError(
                "No repeated observations; random intercept not identifiable."
            )
        design = np.column_stack(
            [np.ones(len(model_data)), model_data[COVARIATES + [marker]].to_numpy()]
        )
        if np.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError("Rank-deficient fixed-effects design.")
        fitted = fit_marker_mixed_model(
            df=model_data,
            marker_colname=marker,
            target_var_colname=TARGET,
            subject_colname=SUBJECT,
            covariate_colnames=COVARIATES,
            n_bootstrap=N_BOOTSTRAP,
            ci_level=CI_LEVEL,
            random_state=RANDOM_STATE,
        )
        result.update(asdict(fitted))
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        result.update(status="failed", error=str(exc))
    return result


def correct_pvalues(results: pd.DataFrame) -> pd.DataFrame:
    """Correct within marker-level-tissue families, retaining failed tests in family size."""
    results = results.copy()
    results["lrt_pvalue_corrected"] = np.nan
    results["n_comparisons"] = 1
    for (_, level, _), group in results.groupby(
        ["Marker", "Level", "Tissue"], sort=False
    ):
        pvalues = group["lrt_pvalue"].astype(float)
        valid = np.isfinite(pvalues)
        if level == "Global":
            results.loc[group.index, "lrt_pvalue_corrected"] = pvalues
            continue
        # A failed test is conservatively represented by p=1 for correction only.
        _, corrected, _, _ = multipletests(
            pvalues.where(valid, 1.0), alpha=ALPHA, method=CORRECTION_METHOD
        )
        results.loc[group.index, "n_comparisons"] = len(group)
        results.loc[group.index, "lrt_pvalue_corrected"] = np.where(
            valid, corrected, np.nan  # type: ignore
        )
    return results


# %%
# =============================================================================
# Load and prepare data
# =============================================================================

reference = read_table(REFERENCE_PATH)
features = read_table(FEATURES_PATH)
reference = reference.loc[reference[Cols.GROUP] == GROUP].copy()
if reference.empty or reference[SESSION_KEYS].isna().any().any():
    raise ValueError("Empty patient sample or missing session identifiers.")
if reference.duplicated(SESSION_KEYS).any():
    raise ValueError("Duplicate sessions in sample reference.")

for column in [Cols.DOB, Cols.DATE_MRI]:
    reference[column] = pd.to_datetime(reference[column].astype(str), format="%Y%m%d")
reference["AgeMRI"] = (reference[Cols.DATE_MRI] - reference[Cols.DOB]).dt.days / 365.25
age_center = reference["AgeMRI"].mean()
reference["Age_centered"] = reference["AgeMRI"] - age_center
reference["Age_squared"] = reference["Age_centered"] ** 2

# Keep the planned ROI set even if a marker is missing in every patient session.
regions = features[REGION_COLUMNS].drop_duplicates().copy()
if regions["Region"].duplicated().any():
    raise ValueError("Inconsistent anatomical metadata for the same region.")
if not regions["Level"].isin(LEVELS).all():
    raise ValueError("Unexpected anatomical level in feature table.")
if not regions["Tissue"].isin(MARKER_TISSUES["Volume_rel"]).all():
    raise ValueError("Unexpected tissue class in feature table.")

clinical = reference[SESSION_KEYS + [TARGET, *COVARIATES]].copy()
df = features.merge(clinical, on=SESSION_KEYS, how="inner", validate="many_to_one")
if df.duplicated(SESSION_KEYS + ["Region"]).any():
    raise ValueError("Duplicate session-region combinations.")
for column in [TARGET, *MARKERS]:
    df[column] = pd.to_numeric(df[column], errors="raise")

# Absent rows indicate incomplete extraction, unlike an explicitly empty ROI.
expected_sessions = pd.MultiIndex.from_frame(reference[SESSION_KEYS])
for region in regions["Region"]:
    actual = pd.MultiIndex.from_frame(df.loc[df["Region"] == region, SESSION_KEYS])
    missing = expected_sessions.difference(actual)
    if len(missing):
        raise ValueError(f"Missing session rows for {region}: {missing.tolist()}")

n_models = sum(regions["Tissue"].isin(MARKER_TISSUES[m]).sum() for m in MARKERS)
print(f"Subjects: {reference[SUBJECT].nunique()}")
print(f"Sessions: {len(reference)}")
print(f"Regions: {len(regions)}")
print(f"Model comparisons: {n_models}")
print(f"Bootstrap iterations per comparison: {N_BOOTSTRAP}")

# %%
# =============================================================================
# Statistical mapping
# =============================================================================

results = []
with tqdm(total=n_models, desc="Statistical mapping") as progress:
    for region in regions.to_dict("records"):
        region_data = df.loc[df["Region"] == region["Region"]]
        for marker in MARKERS:
            if region["Tissue"] not in MARKER_TISSUES[marker]:
                continue
            progress.set_postfix(region=region["Region"], marker=marker)
            result = fit_comparison(region_data, marker)
            results.append({**region, "Marker": marker, **result})
            progress.update(1)

results_df = pd.DataFrame(results)

# %%
# =============================================================================
# Multiple-comparison correction and output
# =============================================================================

results_df = correct_pvalues(results_df)
results_df.to_csv(OUTPUT_PATH, sep=";", index=False, na_rep=NOT_AVAILABLE)

# %%
# =============================================================================
# Generate analysis report
# =============================================================================

summary = []
for (marker, level, tissue), group in results_df.groupby(
    ["Marker", "Level", "Tissue"], sort=False
):
    summary.append(
        {
            "Marker": marker,
            "Level": level,
            "Tissue": tissue,
            "Planned": len(group),
            "Successful": (group["status"] == "ok").sum(),
            "Median delta R2": group["r2_delta"].median(),
            "Maximum delta R2": group["r2_delta"].max(),
            "Significant raw": (group["lrt_pvalue"] < ALPHA).sum(),
            "Significant final": (group["lrt_pvalue_corrected"] < ALPHA).sum(),
        }
    )

issues = results_df.loc[
    (results_df["status"] != "ok")
    | (results_df["n_sessions_excluded"] > 0)
    | (results_df["n_bootstrap_valid"] < results_df["n_bootstrap"]),
    [
        "Region",
        "Marker",
        "Level",
        "Tissue",
        "n_subjects",
        "n_sessions",
        "n_sessions_excluded",
        "n_bootstrap_valid",
        "n_bootstrap",
        "status",
        "error",
    ],
]

with REPORT_PATH.open("w", encoding="utf-8") as file:
    file.write(
        "SEGMENTATION-BASED STATISTICAL MAPPING\n======================================\n\n"
    )
    file.write(
        f"Sample reference: {REFERENCE_PATH}\nImaging features: {FEATURES_PATH}\n\n"
    )
    file.write(f"Group: {GROUP}\nSubjects: {reference[SUBJECT].nunique()}\n")
    file.write(f"Sessions: {len(reference)}\nRegions: {len(regions)}\n")
    file.write(
        f"Model comparisons: {n_models}\nAge centre (years): {age_center:.6f}\n\n"
    )
    baseline = " + ".join(COVARIATES)
    file.write(f"Null: {TARGET} ~ {baseline} + (1 | {SUBJECT})\n")
    file.write(f"Full: {TARGET} ~ {baseline} + Marker + (1 | {SUBJECT})\n")
    file.write(f"Markers: {', '.join(MARKERS)}\n")
    file.write(f"Bootstrap iterations: {N_BOOTSTRAP}\nCI level: {CI_LEVEL}\n")
    file.write(f"Random seed: {RANDOM_STATE}\nAlpha: {ALPHA}\n")
    file.write(
        "Holm correction within each marker, non-global level and tissue class.\n"
    )
    file.write(
        "Global tests uncorrected; failed tests retained in correction family.\n\n"
    )
    file.write("SUMMARY BY MARKER, LEVEL AND TISSUE\n")
    file.write(pd.DataFrame(summary).to_string(index=False) + "\n\n")
    file.write(
        "Significant final uses Holm-corrected p-values for non-global tests "
        "and raw p-values for global tests.\n\n"
    )
    file.write("INDIVIDUAL GLOBAL RESULTS (UNCORRECTED)\n")
    global_results = results_df.loc[results_df["Level"] == "Global"]
    global_columns = [
        "Marker",
        "Tissue",
        "Region",
        "n_subjects",
        "n_sessions",
        "r2_delta",
        "lrt_pvalue",
        "status",
    ]
    # Include the confidence interval columns using the existing result schema.
    ci_columns = [
        column for column in results_df.columns if column.startswith("r2_delta_ci")
    ]
    global_columns[6:6] = ci_columns
    file.write(global_results[global_columns].to_string(index=False) + "\n\n")
    file.write("MISSING OBSERVATIONS AND FIT/BOOTSTRAP ISSUES\n")
    file.write("None\n" if issues.empty else issues.to_string(index=False) + "\n")

print(f"Saved results: {OUTPUT_PATH}")
print(f"Saved report: {REPORT_PATH}")

# %%
