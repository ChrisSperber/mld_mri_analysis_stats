"""Generate descriptive sample statistics for the tract-specific pathology manuscript.

Included patients and controls are taken from the frozen reference sample.
Excluded patients are identified in the master data table as otherwise eligible
patients for whom FOD registration failed.

Subject-level characteristics are reported per unique participant.
Session-level characteristics are reported per MRI examination.
Patients may contribute to both the included and excluded samples if FOD
registration succeeded for some but not all of their sessions.

Outputs:
- CSV snapshot of excluded patient sessions (confidential)
- CSV containing the formatted manuscript table
- Markdown report containing the manuscript table, additional information on
  registration-related exclusions, and missing data
"""

# %%
from pathlib import Path

import pandas as pd

from mld_mri_stats.config import MASTER_DATA_CSV, NOT_APPLICABLE, NOT_AVAILABLE, UNKNOWN
from mld_mri_stats.utils import Cols, PathCols

SCRIPT_PATH = Path(__file__)

REFERENCE_CSV = SCRIPT_PATH.parent.parent / "a_document_sample_reference.csv"

EXCLUDED_CSV = SCRIPT_PATH.with_name(f"{SCRIPT_PATH.stem}_excluded.csv")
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
        na_values=[NOT_AVAILABLE, "Not_applicable", ""],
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
    df[TIME_SINCE_DIAGNOSIS] = float("nan")
    is_patient = df[Cols.GROUP] == "patient"
    diagnosis_year = pd.to_numeric(
        df.loc[is_patient, Cols.DATE_DIAGNOSIS], errors="raise"
    )
    df.loc[is_patient, TIME_SINCE_DIAGNOSIS] = (
        date_mri.loc[is_patient].dt.year - diagnosis_year
    )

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
# Load frozen reference sample and current master data.

reference_df = read_data(REFERENCE_CSV)
master_df = read_data(MASTER_DATA_CSV)

# Check uniqueness of session identifiers.
get_session_keys(reference_df)
get_session_keys(master_df)

# The master table already excludes generally excluded sessions.
master_patients = master_df[master_df[Cols.GROUP] == "patient"].copy()

included_df = reference_df[reference_df[Cols.GROUP] == "patient"].copy()

controls_df = reference_df[reference_df[Cols.GROUP] == "control"].copy()

excluded_df = master_patients[master_patients[PathCols.TRACT_CC1].isna()].copy()

registered_master_df = master_patients[
    master_patients[PathCols.TRACT_CC1].notna()
].copy()

if len(included_df) + len(controls_df) != len(reference_df):
    raise ValueError("Unexpected group labels in the reference sample.")


# %%
# Verify consistency between the frozen reference and current master table.

included_keys = get_session_keys(included_df)
excluded_keys = get_session_keys(excluded_df)
registered_master_keys = get_session_keys(registered_master_df)
master_keys = get_session_keys(master_df)
reference_keys = get_session_keys(reference_df)

if not reference_keys <= master_keys:
    raise ValueError(
        "Some reference sessions are no longer present in the master table:\n"
        f"{reference_keys - master_keys}"
    )

if included_keys & excluded_keys:
    raise ValueError(
        "Some included sessions are now classified as registration failures:\n"
        f"{included_keys & excluded_keys}"
    )

if included_keys != registered_master_keys:
    raise ValueError(
        "The frozen patient sample and the currently registered patient "
        "sample do not match.\n"
        f"Only in reference: {included_keys - registered_master_keys}\n"
        f"Only in master: {registered_master_keys - included_keys}"
    )

# Convert session-level epilepsy status to numeric values.
# Unknown status is treated as no documented diagnosis.
for df in [included_df, excluded_df]:
    df[Cols.EPILEPSY] = pd.to_numeric(
        df[Cols.EPILEPSY].replace(UNKNOWN, 0), errors="raise"
    )

# Verify consistency of subject-level information across all patient sessions,
# including patients who contribute to both samples.
get_subject_data(pd.concat([included_df, excluded_df], ignore_index=True))


# %%
# Calculate age at MRI and prepare samples.

included_df = add_age_at_mri(included_df)
excluded_df = add_age_at_mri(excluded_df)
controls_df = add_age_at_mri(controls_df)

SAMPLES = {
    "MLD included": included_df,
    "MLD excluded": excluded_df,
    "Controls": controls_df,
}

SUBJECT_SAMPLES = {name: get_subject_data(df) for name, df in SAMPLES.items()}

# Store excluded sample for documentation.
# WARNING: Contains confidential data. Must NOT be committed to git.
excluded_df.to_csv(
    EXCLUDED_CSV,
    sep=";",
    index=False,
    na_rep=NOT_AVAILABLE,
)


# %%
# Generate descriptive statistics for each sample.


def describe_sample(
    df: pd.DataFrame,
    subjects: pd.DataFrame,
    is_control: bool,
) -> dict[str, str]:
    """Generate formatted descriptive statistics for one sample."""
    n_subjects = len(subjects)
    n_sessions = len(df)

    sessions_per_subject = df.groupby(Cols.SUBJECT_ID)[Cols.SESSION_ID].nunique()

    result = {
        "Sample composition": "",
        "Participants, n": str(n_subjects),
        "MRI sessions, n": str(n_sessions),
        "Sessions per participant, median (range)": (
            format_median_range(sessions_per_subject)
        ),
        "Subject-level characteristics": "",
        "Sex (female/male), %": format_category_pct(
            subjects[Cols.SEX],
            [FEMALE_LABEL, MALE_LABEL],
        ),
        "MLD form (late-infantile/juvenile), %": (
            NOT_APPLICABLE
            if is_control
            else format_category_pct(
                subjects[Cols.MLD_FORM],
                [LATE_INFANTILE_LABEL, JUVENILE_LABEL],
            )
        ),
        "Therapy, n (%)": "",
    }

    # Therapy categories.
    for raw_label, readable_label in THERAPY_LABELS.items():
        count = subjects[Cols.THERAPY_TYPE].eq(raw_label).sum()

        result[f"  {readable_label}"] = (
            NOT_APPLICABLE if is_control else format_count_pct(count, n_subjects)
        )

    result["  Missing therapy information"] = (
        NOT_APPLICABLE
        if is_control
        else format_count_pct(
            subjects[Cols.THERAPY_TYPE].isna().sum(),
            n_subjects,
        )
    )

    # Session-level characteristics.
    result.update(
        {
            "Session-level characteristics": "",
            "Age at MRI (years), median (IQR)": format_median_iqr(df[AGE]),
            "Age at MRI (years), range": format_range(df[AGE]),
            "Time since MLD diagnosis (years), median (IQR)": (
                NOT_APPLICABLE
                if is_control
                else format_median_iqr(df[TIME_SINCE_DIAGNOSIS])
            ),
            "Time since MLD diagnosis (years), range": (
                NOT_APPLICABLE
                if is_control
                else format_range(df[TIME_SINCE_DIAGNOSIS], decimals=0)
            ),
            "MLD MRI score, median (IQR)": (
                NOT_APPLICABLE
                if is_control
                else format_median_iqr(df[Cols.MLD_MRI_SCORE])
            ),
            "MLD MRI score, range": (
                NOT_APPLICABLE
                if is_control
                else format_range(df[Cols.MLD_MRI_SCORE], decimals=0)
            ),
            "Documented epilepsy diagnosis, n (%)": (
                NOT_APPLICABLE
                if is_control
                else format_count_pct(df[Cols.EPILEPSY].eq(1).sum(), n_sessions)
            ),
            "GMFC-MLD, median (IQR)": (
                NOT_APPLICABLE if is_control else format_median_iqr(df[Cols.GMFC])
            ),
            "GMFC-MLD distribution, n (%)": "",
        }
    )

    for level in range(7):
        count = df[Cols.GMFC].eq(level).sum()

        result[f"  Level {level}"] = (
            NOT_APPLICABLE if is_control else format_count_pct(count, n_sessions)
        )

    return result


# Verify categorical labels before generating the table.
# Prevent unexpected categories from silently disappearing from the output.

# Verify categorical labels before generating the table.
# Unknown sex is permitted but reported in the terminal.

EXPECTED_CATEGORIES = {
    Cols.SEX: {FEMALE_LABEL, MALE_LABEL},
    Cols.MLD_FORM: {LATE_INFANTILE_LABEL, JUVENILE_LABEL},
    Cols.THERAPY_TYPE: set(THERAPY_LABELS),
}

for name, subjects in SUBJECT_SAMPLES.items():
    for column, expected in EXPECTED_CATEGORIES.items():
        if name == "Controls" and column != Cols.SEX:
            continue

        observed = set(subjects[column].dropna().astype(str))

        if column != Cols.THERAPY_TYPE:
            observed = {value.strip().lower() for value in observed}

        unexpected = observed - expected

        if column == Cols.SEX and "unknown" in unexpected:
            n_unknown = (
                subjects[column].astype("string").str.strip().str.lower() == "unknown"
            ).sum()

            print(
                f"WARNING: {name}: Sex is unknown for "
                f"{n_unknown} of {len(subjects)} participants."
            )

            unexpected.remove("unknown")

        if unexpected:
            raise ValueError(f"Unexpected categories in {name}, {column}: {unexpected}")

sample_statistics = {
    name: describe_sample(
        df,
        SUBJECT_SAMPLES[name],
        is_control=(name == "Controls"),
    )
    for name, df in SAMPLES.items()
}

table_df = pd.DataFrame(sample_statistics)
table_df.index.name = "Characteristic"
table_df = table_df.reset_index()

table_df.to_csv(TABLE_CSV, sep=";", index=False)


# %%
# Summarize registration-related exclusions.

included_subject_ids = set(included_df[Cols.SUBJECT_ID])
excluded_subject_ids = set(excluded_df[Cols.SUBJECT_ID])

exclusively_included = included_subject_ids - excluded_subject_ids
exclusively_excluded = excluded_subject_ids - included_subject_ids
partially_included = included_subject_ids & excluded_subject_ids

n_total_patients = len(included_subject_ids | excluded_subject_ids)
n_total_sessions = len(included_df) + len(excluded_df)

registration_summary = {
    "Eligible patients": n_total_patients,
    "Eligible MRI sessions": n_total_sessions,
    "Patients with exclusively successful registrations": (
        format_count_pct(len(exclusively_included), n_total_patients)
    ),
    "Patients with both successful and failed registrations": (
        format_count_pct(len(partially_included), n_total_patients)
    ),
    "Patients with exclusively failed registrations": (
        format_count_pct(len(exclusively_excluded), n_total_patients)
    ),
    "Successfully registered sessions": (
        format_count_pct(len(included_df), n_total_sessions)
    ),
    "Unsuccessfully registered sessions": (
        format_count_pct(len(excluded_df), n_total_sessions)
    ),
}

registration_summary_df = pd.DataFrame(
    registration_summary.items(),
    columns=["Characteristic", "Value"],
)


# %%
# Summarize missing data.

missing_data = {}

for name, df in SAMPLES.items():
    subjects = SUBJECT_SAMPLES[name]
    is_control = name == "Controls"

    missing_counts = {
        "Subject-level variables": "",
    }

    for column in SUBJECT_LEVEL_COLS:
        missing_counts[column] = (
            NOT_APPLICABLE
            if is_control and column != Cols.SEX
            else format_count_pct(
                subjects[column].isna().sum(),
                len(subjects),
            )
        )

    missing_counts["Session-level variables"] = ""

    for column in SESSION_LEVEL_COLS:
        missing_counts[column] = (
            NOT_APPLICABLE
            if is_control and column != AGE
            else format_count_pct(
                df[column].isna().sum(),
                len(df),
            )
        )

    missing_data[name] = missing_counts

missing_df = pd.DataFrame(missing_data)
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
    "- Included MLD patients and controls are based on the frozen "
    "reference sample of the tract-specific pathology analysis.",
    "- Excluded MLD sessions are otherwise eligible MRI sessions for "
    "which FOD registration failed.",
    "- Subject-level characteristics refer to unique participants "
    "within each sample.",
    "- Session-level characteristics refer to individual MRI examinations.",
    "- Patients may contribute to both MLD samples if registration "
    "succeeded for some but not all of their sessions.",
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
    "## Registration-related exclusions",
    "",
    dataframe_to_markdown(registration_summary_df),
    "",
    "## Missing data",
    "",
    "Counts and percentages of missing observations within each sample.",
    "",
    dataframe_to_markdown(missing_df),
    "",
]

REPORT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)

print(f"Excluded sample snapshot: {EXCLUDED_CSV}")
print(f"Descriptive table: {TABLE_CSV}")
print(f"Markdown report: {REPORT_PATH}")

# %%
