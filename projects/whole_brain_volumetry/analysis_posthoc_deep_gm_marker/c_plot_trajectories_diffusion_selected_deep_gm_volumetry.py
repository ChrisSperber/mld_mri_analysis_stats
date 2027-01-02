"""Visualise selected deep GM volumetry and cerebral WM diffusion trajectories.

Use the bilateral thalamus, putamen and pallidum composite relative volume
(% of TIV), cerebral WM median FA and cerebral WM median FOD integral.
All sessions of the documented patient-only sample are retained.

Each marker is residualised separately using an ordinary least-squares
regression with centred age and its square, as in the correlation analysis.
Residuals retain their original units. The figure contains four panels:

A: Age-adjusted FA vs selected deep GM relative volume.
B: Raw FA vs selected deep GM relative volume.
C: Age-adjusted FOD integral vs selected deep GM relative volume.
D: Raw FOD integral vs selected deep GM relative volume.

Marker colour encodes MLD subtype; marker area increases with GMFC score.
Consecutive sessions are connected in chronological order. Darker, thicker
lines indicate increasing GMFC scores; arrows indicate chronological direction.

Prerequisites
-------------
Run a_document_sample.py and b_extract_segmentation_measures.py in the
parent project directory (whole_brain_volumetry), and run
a_extract_selected_deep_gm.py in this script's directory.

Output
------
- Four-panel descriptive figure (.png, same stem as the script).
"""

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from mld_mri_stats.config import NOT_AVAILABLE
from mld_mri_stats.utils import Cols

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_PATH = SCRIPT_PATH.parent.parent
REFERENCE_PATH = PROJECT_PATH / "a_document_sample_reference.csv"
FEATURES_PATH = PROJECT_PATH / "b_extract_segmentation_measures.csv"
SELECTED_GM_PATH = SCRIPT_PATH.with_name("a_extract_deep_gm_measures.csv")
OUTPUT_PATH = SCRIPT_PATH.with_suffix(".png")

SESSION_KEYS = [Cols.SUBJECT_ID, Cols.SESSION_ID]
GM_REGION = "Thalamus_Putamen_Pallidum_GM"
WM_REGION = "Cerebral_WM"
MARKERS = ["Volume_rel", "FA", "FOD_integral"]

SUBTYPE_COLOURS = {
    "juvenile": "#0072B2",
    "late_infantile": "#D55E00",
}
SUBTYPE_LABELS = {
    "juvenile": "Juvenile",
    "late_infantile": "Late infantile",
}

FIGSIZE = (10, 9)
DPI = 300
MARKER_MIN_AREA = 24
MARKER_AREA_STEP = 22
MARKER_ALPHA = 0.9
STABLE_COLOUR = "0.68"
STABLE_LINEWIDTH = 0.8
DETERIORATION_COLOUR = "0.15"
DETERIORATION_LINEWIDTH = 2.0
SHOW_ARROWS = True
ARROW_SIZE = 8


# %%
def read_table(path: Path) -> pd.DataFrame:
    """Read project CSV and preserve subject and session identifiers."""
    return pd.read_csv(
        path,
        sep=";",
        keep_default_na=False,
        na_values=[NOT_AVAILABLE, ""],
        dtype=dict.fromkeys(SESSION_KEYS, str),
    )


def marker_area(gmfc):
    """Scale scatter marker area with GMFC; retain visible markers at GMFC 0."""
    return MARKER_MIN_AREA + MARKER_AREA_STEP * gmfc


def residualise(data: pd.DataFrame) -> pd.DataFrame:
    """Remove linear and quadratic age effects from each imaging measure."""
    age = data["AgeMRI"].to_numpy(dtype=float)
    age = age - age.mean()
    design = np.column_stack([np.ones(len(age)), age, age**2])
    values = data[MARKERS].to_numpy(dtype=float)
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    adjusted = data.copy()
    adjusted[MARKERS] = values - design @ beta
    return adjusted


def plot_trajectories(ax: Axes, data: pd.DataFrame, marker: str) -> None:
    """Connect successive sessions and draw markers above all trajectories."""
    for _, patient in data.groupby(Cols.SUBJECT_ID, sort=False):
        xy = patient[[marker, "Volume_rel"]].to_numpy(dtype=float)
        gmfc = patient[Cols.GMFC].to_numpy(dtype=float)

        for start, end, deterioration in zip(
            xy[:-1], xy[1:], np.diff(gmfc) > 0, strict=True
        ):
            colour = DETERIORATION_COLOUR if deterioration else STABLE_COLOUR
            linewidth = DETERIORATION_LINEWIDTH if deterioration else STABLE_LINEWIDTH
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color=colour,
                linewidth=linewidth,
                zorder=2 if deterioration else 1,
            )
            if SHOW_ARROWS and np.any(start != end):
                delta = end - start
                ax.annotate(
                    "",
                    xy=tuple(start + 0.65 * delta),
                    xytext=tuple(start + 0.35 * delta),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": colour,
                        "lw": linewidth,
                        "mutation_scale": ARROW_SIZE,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    zorder=3,
                )

    for subtype, group in data.groupby(Cols.MLD_FORM, sort=False):
        ax.scatter(
            group[marker],
            group["Volume_rel"],
            s=marker_area(group[Cols.GMFC]),
            color=SUBTYPE_COLOURS[subtype],  # type: ignore
            alpha=MARKER_ALPHA,
            edgecolors="white",
            linewidths=0.5,
            zorder=4,
        )


# %%
# =============================================================================
# Load and prepare session-wise data
# =============================================================================

reference = read_table(REFERENCE_PATH)
features = read_table(FEATURES_PATH)
selected_gm = read_table(SELECTED_GM_PATH)

# Use the complete documented patient sample without additional group filtering.
clinical = reference[
    SESSION_KEYS + [Cols.DOB, Cols.DATE_MRI, Cols.GMFC, Cols.MLD_FORM]
].copy()
for column in [Cols.DOB, Cols.DATE_MRI]:
    clinical[column] = pd.to_datetime(clinical[column].astype(str), format="%Y%m%d")
clinical["AgeMRI"] = (clinical[Cols.DATE_MRI] - clinical[Cols.DOB]).dt.days / 365.25
clinical[Cols.GMFC] = pd.to_numeric(clinical[Cols.GMFC])
clinical[Cols.MLD_FORM] = clinical[Cols.MLD_FORM].str.strip().str.lower()

gm = selected_gm.loc[selected_gm["Region"] == GM_REGION, SESSION_KEYS + ["Volume_rel"]]
wm = features.loc[
    features["Region"] == WM_REGION, SESSION_KEYS + ["FA", "FOD_integral"]
]

data = clinical.merge(gm, on=SESSION_KEYS, validate="one_to_one")
data = data.merge(wm, on=SESSION_KEYS, validate="one_to_one")
data[MARKERS] = data[MARKERS].apply(pd.to_numeric)
data = data.sort_values([Cols.SUBJECT_ID, Cols.DATE_MRI])
adjusted = residualise(data)

print(f"Subjects: {data[Cols.SUBJECT_ID].nunique()}")
print(f"Sessions: {len(data)}")

# %%
# =============================================================================
# Four-panel longitudinal scatter plot
# =============================================================================

sns.set_theme(style="ticks", context="paper", font_scale=1.15)
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharey="col")

panels = [
    ("A", "FA", adjusted, True),
    ("B", "FA", data, False),
    ("C", "FOD_integral", adjusted, True),
    ("D", "FOD_integral", data, False),
]

for ax, (letter, marker, panel_data, is_adjusted) in zip(
    axes.flat, panels, strict=True
):
    plot_trajectories(ax, panel_data, marker)
    xlabel = "Cerebral WM FA" if marker == "FA" else "Cerebral WM FOD integral"
    if is_adjusted:
        ax.axhline(0, color="0.8", linewidth=0.7, linestyle="--", zorder=0)
        ax.axvline(0, color="0.8", linewidth=0.7, linestyle="--", zorder=0)
        ax.set_xlabel(f"{xlabel} (residual)")
        ax.set_ylabel("Selected deep GM relative volume (residual, pp)")
    else:
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Selected deep GM relative volume (% TIV)")
    ax.set_title(letter, loc="left", fontweight="bold")
    sns.despine(ax=ax)

axes[0, 0].set_title("Age-adjusted", loc="center")
axes[0, 1].set_title("Raw values", loc="center")

# One shared legend for subtype, clinical progression and GMFC marker size.
subtype_handles = [
    Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        markersize=7,
        markerfacecolor=colour,
        markeredgecolor="white",
        label=SUBTYPE_LABELS[subtype],
    )
    for subtype, colour in SUBTYPE_COLOURS.items()
]
line_handles = [
    Line2D([], [], color=STABLE_COLOUR, lw=STABLE_LINEWIDTH, label="No GMFC worsening"),
    Line2D(
        [],
        [],
        color=DETERIORATION_COLOUR,
        lw=DETERIORATION_LINEWIDTH,
        label="Worsening GMFC",
    ),
]
gmfc_handles = [
    Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        markersize=np.sqrt(marker_area(score)),
        markerfacecolor="0.45",
        markeredgecolor="none",
        label=f"{score:g}",
    )
    for score in sorted(data[Cols.GMFC].unique())
]

fig.legend(
    handles=subtype_handles + line_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.075),
    ncol=4,
    frameon=False,
)
fig.legend(
    handles=gmfc_handles,
    title="GMFC score",
    loc="lower center",
    bbox_to_anchor=(0.5, 0.015),
    ncol=len(gmfc_handles),
    frameon=False,
)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(OUTPUT_PATH, dpi=DPI, bbox_inches="tight")
plt.close(fig)

print(f"Saved {OUTPUT_PATH}")

# %%
