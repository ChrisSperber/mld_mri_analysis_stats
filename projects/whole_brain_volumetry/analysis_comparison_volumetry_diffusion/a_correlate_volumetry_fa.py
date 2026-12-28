"""Compare age-adjusted regional volumes and FA in MLD patients.

Use relative volumes of original SynthSeg GM, CSF and brainstem ROIs
and total WM, and median FA of geodesic WM subparcels. Compute Kendall
tau-b on residuals of quadratic age regressions. Compare mean absolute
correlations using subject-level bootstrapping with repeated age
adjustment and Holm correction across the three contrasts.

Metastructure correlations are calculated separately from the directly
extracted aggregate measures and are used for visualisation only.

Outputs
-------
- a_correlation_heatmap.png: Regional correlation matrix without ROI labels.
- a_correlation_heatmap_metastructures.png: Labelled correlation matrix of
  bilateral metastructure measures (descriptive).
- a_correlation_distributions.png: Absolute correlations, boxplots, means
  and bootstrap confidence intervals.
- a_correlation_matrix.csv: Full signed regional matrix, ordered anatomically.
- a_correlation_matrix_metastructures.csv: Full signed metastructure matrix.
- a_correlation_report.txt: Sample, methods, block means, contrasts,
  confidence intervals, p-values and variable-wise data availability.
"""

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

from mld_mri_stats.config import NOT_AVAILABLE, RNG_SEED
from mld_mri_stats.utils import Cols

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_PATH = SCRIPT_PATH.parent.parent
REFERENCE_PATH = PROJECT_PATH / "a_document_sample_reference.csv"
FEATURES_PATH = PROJECT_PATH / "b_extract_segmentation_measures.csv"
OUTPUT_DIR = SCRIPT_PATH.parent

GROUP = "patient"
N_BOOTSTRAP = 5000  # Set to 0 for an exploratory run without inference.
CI_LEVEL = 0.95
RANDOM_STATE = RNG_SEED
DPI = 300

SESSION_KEYS = [Cols.SUBJECT_ID, Cols.SESSION_ID]
BLOCKS = ["Volume–volume", "FA–FA", "Volume–FA"]
CONTRASTS = [
    "Volume–volume vs Volume–FA",
    "FA–FA vs Volume–FA",
    "Volume–volume vs FA–FA",
]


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


def residualise(values: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Remove linear and quadratic age effects separately for each variable."""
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


def kendall_matrix(values: np.ndarray) -> np.ndarray:
    """Compute pairwise-complete Kendall tau-b from all pairs of sessions.

    Matrix products avoid calling scipy.stats.kendalltau separately for each
    variable pair in every bootstrap iteration. Ties and missing values are
    accounted for in the denominator.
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

    return correlations


def get_block_indices(n_volume: int, n_fa: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Get unique variable pairs for each of the three correlation blocks."""
    i_v, j_v = np.triu_indices(n_volume, k=1)
    i_f, j_f = np.triu_indices(n_fa, k=1)
    i_cross, j_cross = np.indices((n_volume, n_fa))
    return [
        (i_v, j_v),
        (i_f + n_volume, j_f + n_volume),
        (i_cross.ravel(), j_cross.ravel() + n_volume),
    ]


def block_means(
    matrix: np.ndarray, indices: list[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """Calculate mean absolute tau for fixed sets of variable pairs."""
    return np.array([np.abs(matrix[i, j]).mean() for i, j in indices])


def contrasts(means: np.ndarray) -> np.ndarray:
    """Calculate the three planned differences in mean absolute tau."""
    vv, ff, vf = means
    return np.array([vv - vf, ff - vf, vv - ff])


# %%
# =============================================================================
# Load and prepare patient data
# =============================================================================

reference = read_table(REFERENCE_PATH)
features = read_table(FEATURES_PATH)

reference = reference.loc[reference[Cols.GROUP] == GROUP].copy()
for column in [Cols.DOB, Cols.DATE_MRI]:
    reference[column] = pd.to_datetime(reference[column].astype(str), format="%Y%m%d")
reference["AgeMRI"] = (reference[Cols.DATE_MRI] - reference[Cols.DOB]).dt.days / 365.25

clinical = reference[SESSION_KEYS + ["AgeMRI"]].copy()
df = features.merge(clinical, on=SESSION_KEYS, how="inner", validate="many_to_one")
for marker in ["Volume_rel", "FA"]:
    df[marker] = pd.to_numeric(df[marker], errors="raise").replace(
        [np.inf, -np.inf], np.nan
    )

# Original SynthSeg ROIs, excluding individual original WM labels.
# Total_WM pools cerebral and cerebellar WM from the original segmentation.
is_roi = df["Level"] == "ROI"
is_wm = df["Tissue"] == "WM"
seed_names = df.loc[is_roi & ~is_wm, "Region"].unique()
subparcel_names = [f"{name}_WM" for name in seed_names]
is_subparcel = is_roi & is_wm & df["Region"].isin(subparcel_names)
is_volume = (is_roi & ~is_wm) | (df["Region"] == "Total_WM")

volume = df.loc[is_volume].pivot(
    index=SESSION_KEYS, columns="Region", values="Volume_rel"
)
fa = df.loc[is_subparcel].pivot(index=SESSION_KEYS, columns="Region", values="FA")

# Keep anatomical metadata for ordering the regional presentation.
structure = (
    df[["Region", "Structure"]].drop_duplicates().set_index("Region")["Structure"]
)
groups = (
    structure.reindex(volume.columns).tolist() + structure.reindex(fa.columns).tolist()
)
volume.columns = ["Volume: " + name for name in volume.columns]
fa.columns = ["FA: " + name.removesuffix("_WM") for name in fa.columns]

# Preserve the reference sample and give each session one row.
data = clinical.set_index(SESSION_KEYS).join(volume).join(fa)
data = data.dropna(subset=["AgeMRI"])
age = data["AgeMRI"].to_numpy(dtype=float)
subjects = data.index.get_level_values(Cols.SUBJECT_ID).to_numpy()

n_volume = volume.shape[1]
n_fa = fa.shape[1]
values = data[volume.columns.tolist() + fa.columns.tolist()].to_numpy(dtype=float)
names = volume.columns.tolist() + fa.columns.tolist()

print(f"Subjects: {len(np.unique(subjects))}")
print(f"Sessions: {len(data)}")
print(f"Volume variables: {n_volume}")
print(f"FA variables: {n_fa}")

# %%
# =============================================================================
# Observed correlation matrix and block summaries
# =============================================================================

residuals = residualise(values, age)
matrix = kendall_matrix(residuals)
indices = get_block_indices(n_volume, n_fa)

# Pairwise missingness is permitted, but the tested pair sets are fixed.
# Exclude undefined observed correlations from both descriptive block
# summaries and all bootstrap iterations.
indices = [
    (i[np.isfinite(matrix[i, j])], j[np.isfinite(matrix[i, j])]) for i, j in indices
]
if any(len(i) == 0 for i, _ in indices):
    raise ValueError("At least one correlation block has no valid coefficients.")

observed_means = block_means(matrix, indices)
observed_contrasts = contrasts(observed_means)

# Reorder the presentation only; leave the regional analysis untouched.
order = sorted(range(n_volume), key=lambda i: (groups[i], names[i]))
order += sorted(range(n_volume, len(names)), key=lambda i: (groups[i], names[i]))
boundaries = [
    i
    for i in range(1, len(order))
    if groups[order[i]] != groups[order[i - 1]] and i != n_volume
]
matrix_df = pd.DataFrame(matrix, index=names, columns=names).iloc[order, order]
matrix_df.to_csv(OUTPUT_DIR / "a_correlation_matrix.csv", sep=";", na_rep=NOT_AVAILABLE)

# Descriptive metastructure matrix from directly extracted pooled measures.
is_meta = df["Level"] == "Metastructure"
is_brainstem = is_roi & (df["Structure"] == "Brainstem")
is_meta_volume = (is_meta & ~is_wm) | is_brainstem | (df["Region"] == "Total_WM")
is_meta_fa = is_meta & is_wm

meta_volume = df.loc[is_meta_volume].pivot(
    index=SESSION_KEYS, columns="Region", values="Volume_rel"
)
meta_fa = df.loc[is_meta_fa].pivot(index=SESSION_KEYS, columns="Region", values="FA")
meta_volume.columns = ["Volume: " + name for name in meta_volume.columns]
meta_fa.columns = ["FA: " + name for name in meta_fa.columns]
meta_data = pd.concat([meta_volume, meta_fa], axis=1).reindex(data.index)
meta_residuals = residualise(meta_data.to_numpy(dtype=float), age)
meta_matrix = kendall_matrix(meta_residuals)
meta_matrix_df = pd.DataFrame(
    meta_matrix, index=meta_data.columns, columns=meta_data.columns
)
meta_matrix_df.to_csv(
    OUTPUT_DIR / "a_correlation_matrix_metastructures.csv",
    sep=";",
    na_rep=NOT_AVAILABLE,
)

pair_data = pd.concat(
    [
        pd.DataFrame(
            {
                "Block": block,
                "Absolute_tau": np.abs(matrix[i, j]),
            }
        )
        for block, (i, j) in zip(BLOCKS, indices, strict=True)
    ],
    ignore_index=True,
)

# %%
# =============================================================================
# Subject-level bootstrap
# =============================================================================

rng = np.random.default_rng(RANDOM_STATE)
unique_subjects = np.unique(subjects)
subject_rows = [np.flatnonzero(subjects == subject) for subject in unique_subjects]

bootstrap_means = []
for _ in tqdm(range(N_BOOTSTRAP), desc="Subject-level bootstrap"):
    sampled = rng.integers(len(subject_rows), size=len(subject_rows))
    rows = np.concatenate([subject_rows[k] for k in sampled])

    boot_residuals = residualise(values[rows], age[rows])
    boot_matrix = kendall_matrix(boot_residuals)
    means = block_means(boot_matrix, indices)
    # Omit an iteration if one of the originally valid pairs becomes undefined.
    if np.isfinite(means).all():
        bootstrap_means.append(means)

bootstrap_means = np.asarray(bootstrap_means).reshape(-1, len(BLOCKS))
n_valid = len(bootstrap_means)
bootstrap_contrasts = np.asarray([contrasts(m) for m in bootstrap_means]).reshape(-1, 3)

block_results = pd.DataFrame(
    {
        "Block": BLOCKS,
        "n_pairs": [len(i) for i, _ in indices],
        "Mean_absolute_tau": observed_means,
    }
)
contrast_results = pd.DataFrame(
    {
        "Contrast": CONTRASTS,
        "Difference": observed_contrasts,
    }
)
for col in ["CI_lower", "CI_upper"]:
    block_results[col] = np.nan
    contrast_results[col] = np.nan
contrast_results["p_bootstrap"] = np.nan
contrast_results["p_holm"] = np.nan

if n_valid:
    q = [(1 - CI_LEVEL) / 2, (1 + CI_LEVEL) / 2]
    block_results[["CI_lower", "CI_upper"]] = np.quantile(bootstrap_means, q, axis=0).T
    contrast_results[["CI_lower", "CI_upper"]] = np.quantile(
        bootstrap_contrasts, q, axis=0
    ).T

    # Approximate two-sided test using the centred bootstrap distribution.
    null_contrasts = bootstrap_contrasts - observed_contrasts
    exceedances = (np.abs(null_contrasts) >= np.abs(observed_contrasts)).sum(axis=0)
    pvalues = (exceedances + 1) / (n_valid + 1)
    contrast_results["p_bootstrap"] = pvalues
    contrast_results["p_holm"] = multipletests(pvalues, method="holm")[1]

# %%
# =============================================================================
# Visualisation
# =============================================================================

sns.set_theme(style="white", context="paper")

# Figure A: labelled metastructure matrix for the main manuscript.
meta_labels = [
    name.replace("_", " ")
    .replace("Ventricle CSF CSF", "Ventricular CSF")
    .replace("GM GM", "GM")
    for name in meta_data.columns
]
side = max(8, len(meta_labels) * 0.4)
fig, ax = plt.subplots(figsize=(side + 2, side))
heatmap = sns.heatmap(
    meta_matrix_df,
    mask=np.eye(len(meta_labels), dtype=bool),
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    xticklabels=meta_labels,
    yticklabels=meta_labels,
    cbar_kws={"label": "Kendall τ", "ticks": [-1, -0.5, 0, 0.5, 1], "shrink": 0.85},
    ax=ax,
)
ax.axhline(meta_volume.shape[1], color="black", linewidth=1.5)
ax.axvline(meta_volume.shape[1], color="black", linewidth=1.5)
ax.tick_params(axis="both", labelsize=11, length=0)
ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
colorbar = heatmap.collections[0].colorbar
if colorbar is not None:
    colorbar.ax.tick_params(labelsize=12)
    colorbar.set_label("Kendall τ", fontsize=12)
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "a_correlation_heatmap_metastructures.png",
    dpi=DPI,
    bbox_inches="tight",
)
plt.close(fig)

# Supplementary regional matrix: no ROI labels, anatomically grouped.
fig, ax = plt.subplots(figsize=(8, 8))
heatmap = sns.heatmap(
    matrix_df,
    mask=np.eye(len(names), dtype=bool),
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    xticklabels=False,
    yticklabels=False,
    cbar_kws={"label": "Kendall τ", "ticks": [-1, -0.5, 0, 0.5, 1], "shrink": 0.85},
    ax=ax,
)
for boundary in boundaries:
    ax.axhline(boundary, color="0.35", linewidth=0.5, alpha=0.5)
    ax.axvline(boundary, color="0.35", linewidth=0.5, alpha=0.5)
ax.axhline(n_volume, color="black", linewidth=1.5)
ax.axvline(n_volume, color="black", linewidth=1.5)
colorbar = heatmap.collections[0].colorbar
if colorbar is not None:
    colorbar.ax.tick_params(labelsize=12)
    colorbar.set_label("Kendall τ", fontsize=12)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "a_correlation_heatmap.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# Figure B: descriptive distributions, with mean absolute tau and bootstrap CIs.
fig, ax = plt.subplots(figsize=(6, 4))
sns.stripplot(
    data=pair_data,
    x="Block",
    y="Absolute_tau",
    order=BLOCKS,
    jitter=0.25,
    alpha=0.25,
    size=2,
    color="grey",
    ax=ax,
)
sns.boxplot(
    data=pair_data,
    x="Block",
    y="Absolute_tau",
    order=BLOCKS,
    width=0.3,
    showfliers=False,
    color="white",
    ax=ax,
    boxprops={"facecolor": "none"},
)
ax.scatter(
    range(len(BLOCKS)),
    observed_means,
    marker="D",
    color="darkred",
    s=30,
    zorder=5,
    label="Mean (+95%-CI)",
)
if n_valid:
    # Plot percentile intervals directly: they need not contain the point estimate.
    intervals = block_results[["CI_lower", "CI_upper"]].to_numpy(dtype=float)
    for i, interval in enumerate(intervals):
        ax.plot([i, i], interval, color="darkred", linewidth=2)
ax.set(xlabel="", ylabel="Absolute Kendall tau", ylim=(-0.03, 1.03))
ax.legend(frameon=False)
sns.despine()
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "a_correlation_distributions.png", dpi=DPI, bbox_inches="tight"
)
plt.close(fig)

# %%
# =============================================================================
# Analysis report
# =============================================================================

with (OUTPUT_DIR / "a_correlation_report.txt").open("w", encoding="utf-8") as file:
    file.write("AGE-ADJUSTED VOLUME AND FA CORRELATIONS\n\n")
    file.write(f"Group: {GROUP}\n")
    file.write(f"Subjects: {len(unique_subjects)}\nSessions: {len(data)}\n")
    file.write(
        f"Regional volume variables: {n_volume}\nRegional FA variables: {n_fa}\n"
    )
    file.write(f"Metastructure volume variables: {meta_volume.shape[1]}\n")
    file.write(f"Metastructure FA variables: {meta_fa.shape[1]}\n")
    file.write(
        "Metastructure matrix is descriptive; all inference uses regional measures.\n"
    )
    file.write(f"Bootstrap iterations: {N_BOOTSTRAP}\nValid iterations: {n_valid}\n")
    file.write(f"CI level: {CI_LEVEL}\nRandom seed: {RANDOM_STATE}\n\n")
    file.write("Age adjustment: OLS regression on centred age and its square.\n")
    file.write("Correlations: Kendall tau-b, pairwise-complete observations.\n")
    file.write("All sessions retained; patients with more sessions contribute more.\n")
    file.write("Bootstrap: resample subjects and refit age regressions.\n")
    file.write("Two-sided centred-bootstrap p-values, Holm across three contrasts.\n")
    file.write("Percentile confidence intervals are unadjusted.\n")
    file.write("Undefined observed pairs excluded; bootstrap pair sets held fixed.\n")
    file.write("Relative volumes share a denominator and are not independent.\n\n")
    file.write(block_results.to_string(index=False) + "\n\n")
    file.write(contrast_results.to_string(index=False) + "\n\n")
    file.write("Variables and non-missing residual counts:\n")
    counts = pd.Series(np.isfinite(residuals).sum(axis=0), index=names)
    file.write(counts.reindex(matrix_df.index).to_string() + "\n\n")
    file.write("Metastructures and non-missing residual counts:\n")
    counts = pd.Series(np.isfinite(meta_residuals).sum(axis=0), index=meta_data.columns)
    file.write(counts.to_string() + "\n")

print(block_results.to_string(index=False))
print(contrast_results.to_string(index=False))
print(f"Saved results to {OUTPUT_DIR}")

# %%
