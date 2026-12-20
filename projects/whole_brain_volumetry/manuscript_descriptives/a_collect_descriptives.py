"""Generate descriptive sample statistics for the whole-brain volumetry manuscript.

Includes all eligible MLD patient sessions from the frozen reference sample,
irrespective of imaging modality availability or image processing success.
Controls are not included.

Subject-level characteristics are reported per unique participant.
Session-level characteristics are reported per MRI examination.

Outputs:
- CSV containing the formatted manuscript table
- Markdown report containing the manuscript table and missing data

Requirement: a_document_sample.py must have been run.
"""

# %%
from pathlib import Path

import pandas as pd

from mld_mri_stats.config import MASTER_DATA_CSV, NOT_APPLICABLE, NOT_AVAILABLE, UNKNOWN
from mld_mri_stats.utils import Cols

SCRIPT_PATH = Path(__file__)

REFERENCE_CSV = SCRIPT_PATH.parent.parent / "a_document_sample_reference.csv"

TABLE_CSV = SCRIPT_PATH.with_name(f"{SCRIPT_PATH.stem}_table.csv")
REPORT_PATH = SCRIPT_PATH.with_name(f"{SCRIPT_PATH.stem}_report.md")

SESSION_KEYS = [Cols.SUBJECT_ID, Cols.SESSION_ID]

AGE = "AgeAtMRI"
TIME_SINCE_DIAGNOSIS = "TimeSinceDiagnosis"

SUBJECT_LEVEL_COLS = [
    Cols.SEX,
    Cols.MLD_FORM,
    Cols.THERAPY_TYPE,
]

SESSION_LEVEL_COLS = [
    AGE,
    TIME_SINCE_DIAGNOSIS,
    Cols.MLD_MRI_SCORE,
    Cols.GMFC,
    Cols.EPILEPSY,
]

# Internal therapy labels and their human-readable equivalents.
THERAPY_LABELS = {
    "None": "No therapy",
    "gene_therapy": "Gene therapy",
    "stem_cell_transplant": "Stem cell transplantation",
    UNKNOWN: "Unknown",
}

# Internal category labels (case-insensitive).
FEMALE_LABEL = "female"
MALE_LABEL = "male"
LATE_INFANTILE_LABEL = "late_infantile"
JUVENILE_LABEL = "juvenile"

# %%
# Define helper functions.


def read_data(path: Path) -> pd.DataFrame:
    """Read CSV while preserving 'None' as a valid therapy category."""
    return pd.read_csv(
        path,
        sep=";",
        keep_default_na=False,
        na_values=[NOT_AVAILABLE, NOT_APPLICABLE, ""],
        dtype={
            Cols.SUBJECT_ID: str,
            Cols.SESSION_ID: str,
        },
    )


def get_session_keys(df: pd.DataFrame) -> set[tuple[str, str]]:
    """Return unique subject/session combinations."""
    if df[SESSION_KEYS].isna().any().any():
        raise ValueError("Missing subject or session IDs.")

    if df.duplicated(SESSION_KEYS).any():
        raise ValueError("Duplicate subject/session combinations.")

    return set(df[SESSION_KEYS].itertuples(index=False, name=None))


def add_age_at_mri(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate age at MRI in years from YYYYMMDD-formatted dates."""
    df = df.copy()

    dob = pd.to_datetime(
        df[Cols.DOB].astype("Int64").astype("string"),
        format="%Y%m%d",
    )
    date_mri = pd.to_datetime(
        df[Cols.DATE_MRI].astype("Int64").astype("string"),
        format="%Y%m%d",
    )

    df[AGE] = (date_mri - dob).dt.days / 365.25

    # Diagnosis is recorded as a calendar year only.
    diagnosis_year = pd.to_numeric(df[Cols.DATE_DIAGNOSIS], errors="raise")
    df[TIME_SINCE_DIAGNOSIS] = date_mri.dt.year - diagnosis_year

    if (df[AGE] < 0).any():
        raise ValueError("Negative age at MRI detected.")

    return df


def get_subject_data(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce session-level data to one row per subject."""
    grouped = df.groupby(Cols.SUBJECT_ID)[SUBJECT_LEVEL_COLS]

    # Missing values do not constitute conflicting information.
    inconsistent = grouped.nunique(dropna=True) > 1

    if inconsistent.any().any():
        raise ValueError(
            "Inconsistent subject-level information:\n"
            f"{inconsistent[inconsistent.any(axis=1)]}"
        )

    # Select the first non-missing value of each variable per subject.
    return grouped.first().reset_index()


def format_count_pct(count: int, total: int) -> str:
    """Format absolute count and percentage."""
    if total == 0:
        return NOT_APPLICABLE

    return f"{count} ({100 * count / total:.1f}%)"


def format_category_pct(
    series: pd.Series,
    categories: list[str],
) -> str:
    """Report percentages of specified categories separated by slashes."""
    if len(series) == 0:
        return NOT_APPLICABLE

    normalized = series.astype("string").str.strip().str.lower()

    percentages = [
        100 * normalized.eq(category.lower()).sum() / len(series)
        for category in categories
    ]

    return " / ".join(f"{pct:.1f}" for pct in percentages)


def format_median_iqr(series: pd.Series, decimals: int = 1) -> str:
    """Format median and interquartile interval."""
    series = series.dropna()

    if series.empty:
        return NOT_APPLICABLE

    median = series.median()
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    return f"{median:.{decimals}f} " f"({q1:.{decimals}f}–{q3:.{decimals}f})"


def format_range(series: pd.Series, decimals: int = 1) -> str:
    """Format minimum and maximum."""
    series = series.dropna()

    if series.empty:
        return NOT_APPLICABLE

    return f"{series.min():.{decimals}f}–" f"{series.max():.{decimals}f}"


def format_median_range(
    series: pd.Series,
    median_decimals: int = 1,
    range_decimals: int = 0,
) -> str:
    """Format median and full range."""
    series = series.dropna()

    if series.empty:
        return NOT_APPLICABLE

    median = series.median()
    value_range = format_range(series, range_decimals)

    return f"{median:.{median_decimals}f} ({value_range})"


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Convert a formatted dataframe to a Markdown table."""
    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]

    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(map(str, row)) + " |")

    return "\n".join(lines)


# %%
# Load the frozen volumetry sample and verify that it contains all eligible patients.

patient_df = read_data(REFERENCE_CSV)
master_df = read_data(MASTER_DATA_CSV)

get_session_keys(master_df)

if patient_df.empty or not patient_df[Cols.GROUP].eq("patient").all():
    raise ValueError("The reference sample must contain only MLD patients.")

# Generally excluded sessions have already been removed from the master table.
master_patients = master_df.loc[master_df[Cols.GROUP] == "patient"]
reference_keys = get_session_keys(patient_df)
master_patient_keys = get_session_keys(master_patients)

if reference_keys != master_patient_keys:
    raise ValueError(
        "The frozen reference sample does not match all eligible patient sessions.\n"
        f"Only in reference: {reference_keys - master_patient_keys}\n"
        f"Only in master: {master_patient_keys - reference_keys}"
    )

# Unknown epilepsy status is treated as no documented diagnosis.
patient_df[Cols.EPILEPSY] = pd.to_numeric(
    patient_df[Cols.EPILEPSY].replace(UNKNOWN, 0), errors="raise"
)

for column in [Cols.MLD_MRI_SCORE, Cols.GMFC]:
    patient_df[column] = pd.to_numeric(patient_df[column], errors="raise")

patient_df = add_age_at_mri(patient_df)
subjects = get_subject_data(patient_df)


# %%
# Generate manuscript sample characteristics.


def describe_sample(df: pd.DataFrame, subjects: pd.DataFrame) -> dict[str, str]:
    """Generate formatted descriptive statistics for the patient sample."""
    n_subjects = len(subjects)
    n_sessions = len(df)
    sessions_per_subject = df.groupby(Cols.SUBJECT_ID)[Cols.SESSION_ID].nunique()

    result = {
        "Sample composition": "",
        "Participants, n": str(n_subjects),
        "MRI sessions, n": str(n_sessions),
        "Sessions per participant, median (range)": format_median_range(
            sessions_per_subject
        ),
        "Subject-level characteristics": "",
        "Sex (female/male), %": format_category_pct(
            subjects[Cols.SEX],
            [FEMALE_LABEL, MALE_LABEL],
        ),
        "MLD form (late-infantile/juvenile), %": format_category_pct(
            subjects[Cols.MLD_FORM],
            [LATE_INFANTILE_LABEL, JUVENILE_LABEL],
        ),
        "Therapy, n (%)": "",
    }

    for raw_label, readable_label in THERAPY_LABELS.items():
        count = subjects[Cols.THERAPY_TYPE].eq(raw_label).sum()
        result[f"  {readable_label}"] = format_count_pct(count, n_subjects)

    result["  Missing therapy information"] = format_count_pct(
        subjects[Cols.THERAPY_TYPE].isna().sum(),
        n_subjects,
    )

    result.update(
        {
            "Session-level characteristics": "",
            "Age at MRI (years), median (IQR)": format_median_iqr(df[AGE]),
            "Age at MRI (years), range": format_range(df[AGE]),
            "Time since MLD diagnosis (years), median (IQR)": format_median_iqr(
                df[TIME_SINCE_DIAGNOSIS]
            ),
            "Time since MLD diagnosis (years), range": format_range(
                df[TIME_SINCE_DIAGNOSIS], decimals=0
            ),
            "MLD MRI score, median (IQR)": format_median_iqr(df[Cols.MLD_MRI_SCORE]),
            "MLD MRI score, range": format_range(df[Cols.MLD_MRI_SCORE], decimals=0),
            "Documented epilepsy diagnosis, n (%)": format_count_pct(
                df[Cols.EPILEPSY].eq(1).sum(), n_sessions
            ),
            "GMFC-MLD, median (IQR)": format_median_iqr(df[Cols.GMFC]),
            "GMFC-MLD distribution, n (%)": "",
        }
    )

    for level in range(7):
        count = df[Cols.GMFC].eq(level).sum()
        result[f"  Level {level}"] = format_count_pct(count, n_sessions)

    return result


# Verify categorical labels before generating the table.
EXPECTED_CATEGORIES = {
    Cols.SEX: {FEMALE_LABEL, MALE_LABEL},
    Cols.MLD_FORM: {LATE_INFANTILE_LABEL, JUVENILE_LABEL},
    Cols.THERAPY_TYPE: set(THERAPY_LABELS),
}

for column, expected in EXPECTED_CATEGORIES.items():
    observed = set(subjects[column].dropna().astype(str))

    if column != Cols.THERAPY_TYPE:
        observed = {value.strip().lower() for value in observed}

    unexpected = observed - expected

    if column == Cols.SEX and "unknown" in unexpected:
        n_unknown = (
            subjects[column].astype("string").str.strip().str.lower() == "unknown"
        ).sum()
        print(
            f"WARNING: Sex is unknown for {n_unknown} of {len(subjects)} participants."
        )
        unexpected.remove("unknown")

    if unexpected:
        raise ValueError(f"Unexpected categories in {column}: {unexpected}")

table_df = pd.DataFrame({"Patients": describe_sample(patient_df, subjects)})
table_df.index.name = "Characteristic"
table_df = table_df.reset_index()
table_df.to_csv(TABLE_CSV, sep=";", index=False)


# %%
# Summarize missing data.

missing_counts = {"Subject-level variables": ""}

for column in SUBJECT_LEVEL_COLS:
    missing_counts[column] = format_count_pct(
        subjects[column].isna().sum(), len(subjects)
    )

missing_counts["Session-level variables"] = ""

for column in SESSION_LEVEL_COLS:
    missing_counts[column] = format_count_pct(
        patient_df[column].isna().sum(), len(patient_df)
    )

missing_df = pd.DataFrame({"Patients": missing_counts})
missing_df.index.name = "Variable"
missing_df = missing_df.reset_index()


# %%
# Generate Markdown report.

SECTION_ROWS = {
    "Sample composition",
    "Subject-level characteristics",
    "Therapy, n (%)",
    "Session-level characteristics",
    "GMFC-MLD distribution, n (%)",
}

markdown_table_df = table_df.copy()

markdown_table_df["Characteristic"] = markdown_table_df["Characteristic"].apply(
    lambda value: (f"**{value}**" if value in SECTION_ROWS else value.strip())
)

report_lines = [
    "# Descriptive sample statistics",
    "",
    "## Table 1. Demographic and clinical sample characteristics",
    "",
    dataframe_to_markdown(markdown_table_df),
    "",
    "**Notes:**",
    "",
    "- The sample comprises all eligible MLD patient sessions from the frozen "
    "whole-brain volumetry reference sample. Controls are not included.",
    "- Subject-level characteristics refer to unique participants.",
    "- Session-level characteristics refer to individual MRI examinations.",
    "- Percentages use the total number of participants or sessions "
    "as the denominator, including those with missing values.",
    "- Time since MLD diagnosis was calculated as MRI calendar year "
    "minus diagnosis calendar year because exact diagnosis dates were unavailable.",
    "- Epilepsy diagnosis is reported per MRI session, "
    "with positive diagnosis defined as a value of 1. Unknown status "
    "is treated as no documented diagnosis (0).",
    "- GMFC-MLD: Gross Motor Function Classification in "
    "metachromatic leukodystrophy.",
    "",
    "## Missing data",
    "",
    "Counts and percentages of missing observations in the patient sample.",
    "",
    dataframe_to_markdown(missing_df),
    "",
]

REPORT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)

print(f"Descriptive table: {TABLE_CSV}")
print(f"Markdown report: {REPORT_PATH}")

# %%
