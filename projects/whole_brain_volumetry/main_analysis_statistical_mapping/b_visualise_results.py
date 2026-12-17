"""Visualise segmentation-based associations between MRI markers and GMFC.

Requirements:
    - Run a_statistical_mapping.py in this directory.
    - Run f_ch2_segmentation_demo.sh and g_subparcellate_wm_ch2_demo.py in
      scripts/anatomical_segmentation to generate the CH2 reference maps.

Outputs:
    - b_results_roi_<marker>_<tissue>.nii.gz: eight ROI-level effect size maps
      in native CH2 geometry. Only Holm-significant results are mapped.
    - b_results_global.md: all global results with uncorrected p-values.
    - b_results_metastructures.md: all metastructure results with Holm p-values.
    - b_visualise_results_report.txt: mapping summary and omitted/absent ROIs.

The original left/right cerebral WM ROIs (labels 2 and 41) are omitted from
visualisation because they overlap the finer WM subregions. Cerebellar WM
is mapped using SynthSeg. Statistical results and corrections are unchanged.
"""

# %%
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from mld_mri_stats.config import NOT_AVAILABLE, TEMPORARY_DATA_DIR
from mld_mri_stats.utils import load_nifti

# =============================================================================
# Configuration
# =============================================================================
SCRIPT_PATH = Path(__file__).resolve()
RESULTS_PATH = SCRIPT_PATH.with_name("a_statistical_mapping.csv")
IMAGE_DIR = TEMPORARY_DATA_DIR / "ch2_pipeline_demo"
SEG_PATH = IMAGE_DIR / "ch2_synthseg_labels.nii.gz"
WM_PATH = IMAGE_DIR / "ch2_wm_subparcellation.nii.gz"
OUTPUT_DIR = SCRIPT_PATH.parent
REPORT_PATH = SCRIPT_PATH.with_name(f"{SCRIPT_PATH.stem}_report.txt")

ALPHA = 0.05
CEREBRAL_WM_IDS = {2, 41}
ROI_FAMILIES = [
    ("Volume_rel", "GM"),
    ("Volume_rel", "WM"),
    ("Volume_rel", "CSF"),
    ("Volume_rel", "Mixed"),
    ("FA", "WM"),
    ("FOD_integral", "WM"),
    ("qT1", "GM"),
    ("qT1", "WM"),
]
MARKER_NAMES = {
    "Volume_rel": "Relative volume",
    "FA": "FA",
    "FOD_integral": "FOD integral",
    "qT1": "qT1",
}
TISSUE_ORDER = ["GM", "WM", "CSF", "Mixed"]


# %%
def format_number(value: float, spec: str = ".3f") -> str:
    """Format finite statistics; use a dash for unavailable results."""
    return format(value, spec) if np.isfinite(value) else "—"


def format_pvalue(value: float) -> str:
    """Format p-values for a publication table."""
    if not np.isfinite(value):
        return "—"
    if value < 0.001:  # noqa: PLR2004
        return "<0.001"
    # Avoid displaying a significant value as exactly 0.050 after rounding.
    if value < ALPHA and round(value, 3) >= ALPHA:
        return format(value, ".4g")
    return format(value, ".3f")


def write_results_table(results: pd.DataFrame, level: str, path: Path) -> None:
    """Export all results at one anatomical level as a Markdown table."""
    table = results.loc[results["Level"] == level].copy()
    if table.empty:
        raise ValueError(f"No results for {level}")
    table["tissue_order"] = table["Tissue"].map(TISSUE_ORDER.index)
    table["marker_order"] = table["Marker"].map(list(MARKER_NAMES).index)
    table = table.sort_values(["tissue_order", "Region", "marker_order"])
    global_level = level == "Global"
    p_col = "lrt_pvalue" if global_level else "lrt_pvalue_corrected"
    p_header = "p (uncorrected)" if global_level else "p (Holm)"
    lines = [
        f"# {level} results",
        "",
        f"| Region | Tissue | Marker | ΔR² [95% CI] | β | {p_header} |",
        "|---|---|---|---|---:|---:|",
    ]
    for row in table.to_dict("records"):
        effect = format_number(row["r2_delta"])
        low = format_number(row["r2_delta_ci_low"])
        high = format_number(row["r2_delta_ci_high"])
        p = row[p_col]
        cells = [
            f"{effect} [{low}, {high}]",
            format_number(row["beta_marker"], ".3g"),
            format_pvalue(p),
        ]
        if row["status"] == "ok" and np.isfinite(p) and p < ALPHA:
            cells = [f"**{cell}**" for cell in cells]
        region = row["Region"].replace("_", " ")
        lines.append(
            "| "
            + " | ".join([region, row["Tissue"], MARKER_NAMES[row["Marker"]], *cells])
            + " |"
        )
    lines.extend(
        [
            "",
            "ΔR²: incremental marginal R² beyond centred quadratic age; "
            "95% CI: subject-level percentile bootstrap confidence interval; "
            "β: unstandardised marker regression coefficient. "
            "P-values are from likelihood-ratio tests.",
            (
                "Global tests are uncorrected."
                if global_level
                else (
                    "Holm correction is performed separately within each marker and tissue"
                    "and class at the metastructure level."
                )
            ),
            f"Bold statistics indicate p < {ALPHA:g}. A dash indicates an unavailable estimate.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def map_roi_results(group: pd.DataFrame, maps: dict) -> tuple[np.ndarray, list[str]]:
    """Project significant ROI effects onto their corresponding CH2 label masks."""
    output = np.zeros(maps["seg"].shape, dtype=np.float32)
    occupied = np.zeros(output.shape, dtype=bool)
    significant = group.loc[
        (group["status"] == "ok") & (group["lrt_pvalue_corrected"] < ALPHA)
    ]
    messages = [f"Tested ROIs: {len(group)}", f"Significant ROIs: {len(significant)}"]
    n_mapped = 0
    for row in significant.itertuples(index=False):
        label = int(row.Region_ID)  # pyright: ignore[reportArgumentType]
        if (
            row.Tissue == "WM"
            and label in CEREBRAL_WM_IDS
            and not row.Region.endswith("_WM")  # type: ignore
        ):
            messages.append(f"Omitted overlapping ROI: {row.Region} (ID {label})")
            continue
        # WM seed labels reuse GM numeric IDs; the suffix identifies their source.
        source = "wm" if row.Tissue == "WM" and row.Region.endswith("_WM") else "seg"  # type: ignore
        mask = maps[source] == label
        if not mask.any():
            messages.append(
                f"Absent template label: {row.Region} (ID {label}, {source})"
            )
            continue
        if not np.isfinite(row.r2_delta):  # type: ignore
            messages.append(f"Unavailable effect size: {row.Region}")
            continue
        if np.any(occupied[mask]):
            raise ValueError(f"Overlapping mapped ROI: {row.Region}")
        output[mask] = row.r2_delta  # type: ignore
        occupied[mask] = True
        n_mapped += 1
    messages.append(f"Mapped ROIs: {n_mapped}")
    if n_mapped:
        values = output[occupied]
        messages.append(
            f"Mapped delta R2 range: {values.min():.6f} to {values.max():.6f}"
        )
    else:
        messages.append("Empty overlay: no significant mappable ROIs.")
    if np.any(output < 0):
        messages.append(
            "Negative delta R2 retained; adjust viewer colour scale if needed."
        )
    return output, messages


def save_effect_map(data: np.ndarray, reference, path: Path) -> None:
    """Save an unscaled float32 NIfTI in the original reference geometry."""
    image = nib.Nifti1Image(data, reference.affine, header=reference.header.copy())
    image.set_data_dtype(np.float32)
    image.header.set_slope_inter(1.0, 0.0)
    image.header["cal_min"] = float(data.min())
    image.header["cal_max"] = float(data.max())
    image.header.set_intent("none")
    nib.save(image, path)


# %%
# Load statistical results and native CH2 segmentations.
results = pd.read_csv(
    RESULTS_PATH, sep=";", keep_default_na=False, na_values=[NOT_AVAILABLE, ""]
)
seg_img = load_nifti(SEG_PATH, canonical=False)
wm_img = load_nifti(WM_PATH, canonical=False)
if seg_img.shape != wm_img.shape or not np.allclose(
    seg_img.affine,  # type: ignore
    wm_img.affine,  # type: ignore
    atol=1e-4,
    rtol=0,
):
    raise ValueError("CH2 segmentation and WM subparcellation grids differ.")
maps = {
    "seg": np.asarray(seg_img.dataobj, dtype=np.int32),
    "wm": np.asarray(wm_img.dataobj, dtype=np.int32),
}
roi_results = results.loc[results["Level"] == "ROI"]
if roi_results.duplicated(["Marker", "Region"]).any():
    raise ValueError("Duplicate ROI-marker results.")
# %%
# Export ROI-level effect size maps, including empty maps for nonsignificant families.
report = [
    "SEGMENTATION-BASED STATISTICAL MAPPING: VISUALISATION",
    f"Input: {RESULTS_PATH}",
    f"Reference segmentation: {SEG_PATH}",
    f"WM subparcellation: {WM_PATH}",
    f"Significance threshold: Holm-corrected p < {ALPHA:g}",
    "Original cerebral WM ROIs (2, 41) omitted from all overlays, regardless of significance.",
    "Cerebellar WM mapped from SynthSeg; cerebral WM subregions from geodesic parcellation.",
    "No p-values recalculated. Effect sizes are not signed by beta.",
]
for marker, tissue in ROI_FAMILIES:
    group = roi_results.loc[
        (roi_results["Marker"] == marker) & (roi_results["Tissue"] == tissue)
    ]
    if group.empty:
        raise ValueError(f"Missing ROI analysis family: {marker}, {tissue}")
    output, messages = map_roi_results(group, maps)
    path = OUTPUT_DIR / f"b_results_roi_{marker}_{tissue}.nii.gz"
    save_effect_map(output, seg_img, path)
    report.extend(["", path.name, *messages])
    print(f"Saved: {path.name}")
# %%
# Export publication tables and mapping report.
for level, filename in [
    ("Global", "b_results_global.md"),
    ("Metastructure", "b_results_metastructures.md"),
]:
    path = OUTPUT_DIR / filename
    write_results_table(results, level, path)
    report.extend(["", f"{filename}: {(results['Level'] == level).sum()} results"])
    print(f"Saved: {path.name}")
REPORT_PATH.write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"Saved: {REPORT_PATH.name}")
# %%
