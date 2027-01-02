"""Model GMFC associations with selected deep GM volume and qT1.

Run a_extract_selected_deep_gm.py first. Use the same mixed models, age
adjustment and subject bootstrap as the main whole-brain mapping analysis.

Outputs:
    - results in csv format
    - results in md format, mirroring the format of the main analyses
"""

# %%
import warnings
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from tqdm import tqdm

from mld_mri_stats.config import NOT_AVAILABLE, RNG_SEED
from mld_mri_stats.mixed_models import MixedMarkerResult, fit_marker_mixed_model
from mld_mri_stats.utils import Cols

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_PATH = SCRIPT_PATH.parent.parent
REFERENCE_PATH = PROJECT_PATH / "a_document_sample_reference.csv"
FEATURES_PATH = SCRIPT_PATH.with_name("a_extract_deep_gm_measures.csv")
OUTPUT_PATH = SCRIPT_PATH.with_suffix(".csv")
TABLE_PATH = SCRIPT_PATH.with_suffix(".md")

GROUP = "patient"
TARGET = Cols.GMFC
SUBJECT = Cols.SUBJECT_ID
SESSION_KEYS = [SUBJECT, Cols.SESSION_ID]
COVARIATES = ["Age_centered", "Age_squared"]
REGION_COLUMNS = ["Region", "Region_ID", "Structure", "Tissue", "Hemisphere", "Level"]
MARKERS = {"Volume_rel": "Relative volume", "qT1": "qT1"}

N_BOOTSTRAP = 1000  # Set to 0 for an initial run without confidence intervals.
CI_LEVEL = 0.95
ALPHA = 0.05


# %%
def read_table(path: Path) -> pd.DataFrame:
    """Read project CSV while preserving session identifiers."""
    return pd.read_csv(
        path,
        sep=";",
        keep_default_na=False,
        na_values=[NOT_AVAILABLE, ""],
        dtype=dict.fromkeys(SESSION_KEYS, str),
    )


def fit_comparison(region_data: pd.DataFrame, marker: str) -> dict:
    """Fit the same nested mixed models as in the main mapping analysis."""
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
        ):  # noqa: PLR2004
            raise ValueError("Insufficient variation in marker or outcome.")
        if (
            len(model_data) <= len(COVARIATES) + 2
            or model_data[SUBJECT].nunique() < 2  # noqa: PLR2004
        ):
            raise ValueError("Insufficient observations for model fitting.")
        if model_data[SUBJECT].nunique() == len(model_data):
            raise ValueError(
                "No repeated observations; random intercept not identifiable."
            )
        design = np.column_stack(
            [np.ones(len(model_data)), model_data[COVARIATES + [marker]].to_numpy()]
        )
        if np.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError("Rank-deficient fixed-effects design.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fitted = fit_marker_mixed_model(
                df=model_data,
                marker_colname=marker,
                target_var_colname=TARGET,
                subject_colname=SUBJECT,
                covariate_colnames=COVARIATES,
                n_bootstrap=N_BOOTSTRAP,
                ci_level=CI_LEVEL,
                random_state=RNG_SEED,
            )
        result.update(asdict(fitted))
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        result.update(status="failed", error=str(exc))
    return result


def format_number(value: float, spec: str = ".3f") -> str:
    """Format finite statistics; use a dash for unavailable results."""
    return format(value, spec) if pd.notna(value) and np.isfinite(value) else "—"


def format_pvalue(value: float) -> str:
    """Match the p-value formatting in the main results tables."""
    if pd.isna(value) or not np.isfinite(value):
        return "—"
    if value < 0.001:  # noqa: PLR2004
        return "<0.001"
    if value < ALPHA and round(value, 3) >= ALPHA:
        return format(value, ".4g")
    return format(value, ".3f")


def write_results_table(results: pd.DataFrame) -> None:
    """Export a publication table matching the main metastructure table."""
    lines = [
        "# Selected deep GM results",
        "",
        "| Region | Tissue | Marker | ΔR² [95% CI] | β | p (Holm) |",
        "|---|---|---|---|---:|---:|",
    ]
    for row in results.to_dict("records"):
        effect = format_number(row["r2_delta"])
        low = format_number(row["r2_delta_ci_low"])
        high = format_number(row["r2_delta_ci_high"])
        pvalue = row["lrt_pvalue_corrected"]
        cells = [
            f"{effect} [{low}, {high}]",
            format_number(row["beta_marker"], ".3g"),
            format_pvalue(pvalue),
        ]
        if row["status"] == "ok" and pd.notna(pvalue) and pvalue < ALPHA:
            cells = [f"**{cell}**" for cell in cells]
        region = row["Region"].replace("_", " ")
        lines.append(
            "| "
            + " | ".join([region, row["Tissue"], MARKERS[row["Marker"]], *cells])
            + " |"
        )
    lines.extend(
        [
            "",
            "ΔR²: incremental marginal R² beyond centred quadratic age; "
            "95% CI: subject-level percentile bootstrap confidence interval; "
            "β: unstandardised marker regression coefficient. "
            "P-values are from likelihood-ratio tests.",
            "Holm correction follows the main analysis: one metastructure per marker, "
            "so corrected and raw p-values are identical.",
            "This exploratory post-hoc analysis does not adjust for selection of the regions.",
            f"Bold statistics indicate p < {ALPHA:g}. A dash indicates an unavailable estimate.",
            "",
        ]
    )
    TABLE_PATH.write_text("\n".join(lines), encoding="utf-8")


# %%
# Patient sample and centred quadratic age, as in the main mapping.
reference = read_table(REFERENCE_PATH)
features = read_table(FEATURES_PATH)
reference = reference.loc[reference[Cols.GROUP] == GROUP].copy()

for column in [Cols.DOB, Cols.DATE_MRI]:
    reference[column] = pd.to_datetime(reference[column].astype(str), format="%Y%m%d")
reference["AgeMRI"] = (reference[Cols.DATE_MRI] - reference[Cols.DOB]).dt.days / 365.25
reference["Age_centered"] = reference["AgeMRI"] - reference["AgeMRI"].mean()
reference["Age_squared"] = reference["Age_centered"] ** 2

region = features[REGION_COLUMNS].drop_duplicates()

clinical = reference[SESSION_KEYS + [TARGET, *COVARIATES]]
df = features.merge(clinical, on=SESSION_KEYS, how="inner", validate="one_to_one")
for column in [TARGET, *MARKERS]:
    df[column] = pd.to_numeric(df[column], errors="raise")

# %%
# Two marker comparisons with the same baseline model specification.
results = []
metadata = region.to_dict("records")[0]
for marker in tqdm(MARKERS, desc="Statistical mapping"):
    result = fit_comparison(df, marker)
    results.append({**metadata, "Marker": marker, **result})

results_df = pd.DataFrame(results)
# One test per marker-level-tissue family: Holm is the identity.
results_df["lrt_pvalue_corrected"] = results_df["lrt_pvalue"]
results_df["n_comparisons"] = 1

results_df.to_csv(OUTPUT_PATH, sep=";", index=False, na_rep=NOT_AVAILABLE)
write_results_table(results_df)

print(f"Saved results: {OUTPUT_PATH}")
print(f"Saved table: {TABLE_PATH}")

# %%
