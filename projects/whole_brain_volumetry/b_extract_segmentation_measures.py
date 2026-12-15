"""Extract anatomical ROI volumes and median MRI measures for the documented sample.

Individual labels retain laterality; all metastructures pool hemispheres.
Volumes are calculated in native segmentation space, relative to the volume
of all nonzero SynthSeg labels. FA and FOD integral are extracted in WM only;
qT1 is extracted in GM and WM. Medians are calculated from pooled voxels.

Requirements:
    - /scripts/anatomical_segmentation/d_fetch_freesurfer_labelmap ran

Outputs:
    - long-format csv table of measures
    - Extraction summary and quality control txt
"""

# %%
from pathlib import Path

import ants
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from tqdm import tqdm

from mld_mri_stats.config import (
    DATA_MASTER_DIR,
    NOT_AVAILABLE,
    REPO_ROOT,
    TEMPORARY_DATA_DIR,
)
from mld_mri_stats.feature_extraction import extract_roi_quantile
from mld_mri_stats.utils import (
    NON_REQUIRED_LABEL_STRUCTURES_WM_SUBPARCELLATION,
    Cols,
    PathCols,
    load_nifti,
)

SCRIPT_PATH = Path(__file__)
REFERENCE_PATH = SCRIPT_PATH.with_name("a_document_sample_reference.csv")
OUTPUT_PATH = SCRIPT_PATH.with_suffix(".csv")
REPORT_PATH = SCRIPT_PATH.with_name(f"{SCRIPT_PATH.stem}_report.txt")
LABELMAP_PATH = (
    REPO_ROOT / "scripts/anatomical_segmentation/d_fetch_freesurfer_labelmap.csv"
)

CEREBRAL_WM_IDS = [2, 41]
REQUIRED_PATH_COLS = [PathCols.T1, PathCols.FA, PathCols.FOD_INTEGRAL, PathCols.QT1]

# %%


def same_grid(image, reference):
    """Check voxel grid and physical geometry."""
    return image.shape == reference.shape and np.allclose(
        image.affine, reference.affine, atol=1e-4, rtol=0
    )


def _tissue_for_structure(structure):
    if structure == "White_Matter":
        return "WM"
    if structure == "Ventricle_CSF":
        return "CSF"
    if structure == "Brainstem":
        return "Mixed"
    return "GM"


def build_rois(labels, wm_labels):
    """Define masks by source map and label IDs, without duplicating label definitions."""
    rois = []

    def add(  # noqa: PLR0913, PLR0917
        region, structure, tissue, level, source, ids, hemisphere="Bilateral"
    ):
        rois.append(
            {
                "Region": region,
                "Region_ID": ids[0] if level == "ROI" else np.nan,
                "Structure": structure,
                "Tissue": tissue,
                "Hemisphere": hemisphere,
                "Level": level,
                "source": source,
                "ids": ids,
            }
        )

    # Original SynthSeg regions, including lateralised cerebral/cerebellar WM.
    for row in labels.itertuples(index=False):
        add(
            row.Label,
            row.Structure,
            _tissue_for_structure(row.Structure),
            "ROI",
            "seg",
            [row.id],
            row.Hemisphere,
        )

    # WM subregions reuse seed label IDs but have distinct names and tissue type.
    for row in wm_labels.itertuples(index=False):
        add(
            f"{row.Label}_WM",
            row.Structure,
            "WM",
            "ROI",
            "wm",
            [row.id],
            row.Hemisphere,
        )

    # Bilateral metastructures (including lobes, deep GM, cerebellum and CSF).
    for structure, group in labels.groupby("Structure", sort=False):
        tissue = _tissue_for_structure(structure)
        hemisphere = "None" if (group["Hemisphere"] == "None").all() else "Bilateral"
        # Brainstem already exists as a single individual ROI; avoid duplicating it.
        if structure == "Brainstem":
            continue
        region = "Total_WM" if structure == "White_Matter" else f"{structure}_{tissue}"
        level = "Global" if structure == "White_Matter" else "Metastructure"
        add(region, structure, tissue, level, "seg", group["id"].tolist(), hemisphere)

    for structure, group in wm_labels.groupby("Structure", sort=False):
        add(
            f"{structure}_WM",
            structure,
            "WM",
            "Metastructure",
            "wm",
            group["id"].tolist(),
        )

    # Global masks come from SynthSeg, not the potentially incomplete WM subparcellation.
    cortical_ids = labels.loc[labels["id"] >= 1000, "id"].tolist()  # noqa: PLR2004
    gm_ids = labels.loc[
        labels["Structure"].map(_tissue_for_structure) == "GM", "id"
    ].tolist()
    add("Cortical_GM", "Cortical", "GM", "Global", "seg", cortical_ids)
    add("Total_GM", "Total_GM", "GM", "Global", "seg", gm_ids)
    add("Cerebral_WM", "Cerebral", "WM", "Global", "seg", CEREBRAL_WM_IDS)
    # Total_WM above already covers total cerebral + cerebellar WM.
    return rois


def extract_median(image, mask, metric, context, issues):
    """Document invalid samples and reuse the project's median extraction helper."""
    n_invalid = int(np.count_nonzero(~np.isfinite(image[mask])))
    if n_invalid:
        issues.append(
            f"{context}: {metric}: {n_invalid}/{mask.sum()} non-finite voxels"
        )
    return extract_roi_quantile(image, mask)


# %%
# Load sample reference and anatomical lookup table.
df = pd.read_csv(
    REFERENCE_PATH,
    sep=";",
    na_values=[NOT_AVAILABLE],
    dtype={Cols.SUBJECT_ID: str, Cols.SESSION_ID: str},
)
labels = pd.read_csv(LABELMAP_PATH, sep=";", keep_default_na=False)
labels = labels.loc[labels["id"] != 0].copy()
wm_labels = labels.loc[
    ~labels["Structure"].isin(NON_REQUIRED_LABEL_STRUCTURES_WM_SUBPARCELLATION)
    & labels["Hemisphere"].isin(["Left", "Right"])
]
rois = build_rois(labels, wm_labels)

# Resolve and validate all required paths before starting extraction.
sessions = []
for _, session in df.iterrows():
    base = f"sub-{session[Cols.SUBJECT_ID]}_ses-{session[Cols.SESSION_ID]}"
    paths = {}
    for column in REQUIRED_PATH_COLS:
        if pd.isna(session[column]) or not str(session[column]).strip():
            raise ValueError(f"{base}: missing {column}")
        paths[column] = DATA_MASTER_DIR / session[column]
    paths.update(
        {
            "seg": TEMPORARY_DATA_DIR / "synthseg" / f"{base}_synthseg_labels.nii.gz",
            "wm": TEMPORARY_DATA_DIR
            / "white_matter_subparcellation"
            / f"{base}_wm_subparcellation.nii.gz",
            "affine": TEMPORARY_DATA_DIR
            / "registration_T1_to_FA"
            / f"{base}_T1_to_FA_0GenericAffine.mat",
        }
    )
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"{base}: {path}")
    sessions.append((session, base, paths))

# %%
# Extract measures in native SynthSeg space.
results = []
issues = []
for session, base, paths in tqdm(sessions, desc="Extracting segmentation measures"):
    seg_img = load_nifti(paths["seg"], canonical=False)
    wm_img = load_nifti(paths["wm"], canonical=False)
    if not same_grid(wm_img, seg_img):
        raise ValueError(f"{base}: segmentation and WM subparcellation grid mismatch")
    seg = np.asarray(seg_img.dataobj, dtype=np.int32)
    wm = np.asarray(wm_img.dataobj, dtype=np.int32)
    voxel_ml = float(np.prod(seg_img.header.get_zooms()[:3]) / 1000)
    tiv_voxels = int(np.count_nonzero(seg))
    if tiv_voxels == 0:
        raise ValueError(f"{base}: empty SynthSeg segmentation")
    tiv_ml = tiv_voxels * voxel_ml

    unknown = np.setdiff1d(np.unique(seg), [0, *labels["id"]])
    if unknown.size:
        raise ValueError(f"{base}: unknown SynthSeg labels: {unknown.tolist()}")
    unknown_wm = np.setdiff1d(np.unique(wm), [0, *wm_labels["id"]])
    if unknown_wm.size:
        raise ValueError(f"{base}: unknown WM labels: {unknown_wm.tolist()}")
    cerebral_wm = np.isin(seg, CEREBRAL_WM_IDS)
    if np.any((wm != 0) & ~cerebral_wm):
        raise ValueError(f"{base}: WM subparcellation outside cerebral WM")
    unassigned = int(np.count_nonzero(cerebral_wm & (wm == 0)))
    if unassigned:
        issues.append(f"{base}: {unassigned} unassigned cerebral WM voxels")

    # The stored registration maps T1 to FA. Invert it to resample diffusion to T1.
    # Read all ANTs images directly to keep array axes consistent with native NIfTI.
    fixed = ants.image_read(str(paths["seg"]))
    images = {}
    for metric, column in [
        ("FA", PathCols.FA),
        ("FOD_integral", PathCols.FOD_INTEGRAL),
    ]:
        moving = ants.image_read(str(paths[column]))
        moved = ants.apply_transforms(
            fixed=fixed,
            moving=moving,
            transformlist=[str(paths["affine"])],
            whichtoinvert=[True],
            interpolator="linear",
            defaultvalue=0.0,  # type: ignore
        )
        images[metric] = moved.numpy()  # type: ignore

    # qT1 is assumed to be in the same physical space as T1. Cropping can change
    # the grid, so resample by header geometry only if needed (no registration).
    qt1_img = load_nifti(paths[PathCols.QT1], canonical=False)
    if not same_grid(qt1_img, seg_img):
        issues.append(
            f"{base}: qT1 resampled to segmentation grid using header geometry"
        )
        qt1_float = nib.Nifti1Image(qt1_img.get_fdata(dtype=np.float32), qt1_img.affine)
        qt1_img = resample_from_to(
            qt1_float,
            (seg_img.shape, seg_img.affine),
            order=1,
            mode="constant",
            cval=np.nan,
        )
    images["qT1"] = qt1_img.get_fdata(dtype=np.float32)
    # Zero/negative qT1 is not a valid relaxation time. Preserve diffusion zeros.
    images["qT1"][images["qT1"] <= 0] = np.nan

    maps = {"seg": seg, "wm": wm}
    for roi in rois:
        mask = np.isin(maps[roi["source"]], roi["ids"])
        n_voxels = int(np.count_nonzero(mask))
        context = f"{base}, {roi['Region']}"
        result = {
            Cols.SUBJECT_ID: session[Cols.SUBJECT_ID],
            Cols.SESSION_ID: session[Cols.SESSION_ID],
            **{
                key: value for key, value in roi.items() if key not in ("source", "ids")
            },
            "TIV_ml": tiv_ml,
            "Volume_ml": n_voxels * voxel_ml,
            "Volume_rel": 100 * n_voxels / tiv_voxels,
            "FA": np.nan,
            "FOD_integral": np.nan,
            "qT1": np.nan,
        }
        if n_voxels == 0:
            issues.append(f"{context}: empty ROI (zero volume)")
        else:
            if roi["Tissue"] == "WM":
                for metric in ("FA", "FOD_integral"):
                    result[metric] = extract_median(
                        images[metric], mask, metric, context, issues
                    )
            if roi["Tissue"] in ("GM", "WM"):
                result["qT1"] = extract_median(
                    images["qT1"], mask, "qT1", context, issues
                )
        results.append(result)

# %%
# Save extraction results and quality-control report.
output = pd.DataFrame(results)
output["Region_ID"] = output["Region_ID"].astype("Int64")
output.to_csv(OUTPUT_PATH, sep=";", index=False, na_rep=NOT_AVAILABLE)

report = [
    "Segmentation-based MRI feature extraction",
    f"Subjects: {df[Cols.SUBJECT_ID].nunique()}",
    f"Sessions: {len(df)}",
    f"ROIs per session: {len(rois)}",
    f"Output rows: {len(output)}",
    "Relative volume: percentage of all nonzero SynthSeg voxels.",
    "Metastructures pooled bilaterally; original ROI laterality retained.",
    "FA and FOD integral: WM only. qT1: GM and WM only, original units.",
    "Global cerebral WM includes unassigned voxels from the original segmentation.",
    "Regions at different levels overlap; do not sum volumes across levels.",
    "",
    "Extraction completeness (nonmissing / applicable nonempty ROIs):",
]
for metric, tissues in [
    ("FA", ["WM"]),
    ("FOD_integral", ["WM"]),
    ("qT1", ["GM", "WM"]),
]:
    applicable = output.loc[
        output["Tissue"].isin(tissues) & (output["Volume_ml"] > 0), metric
    ]
    report.append(f"{metric}: {applicable.notna().sum()} / {len(applicable)}")
report.extend(["", f"QC observations: {len(issues)}", *(issues or ["None"])])
REPORT_PATH.write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"Saved {OUTPUT_PATH}")
print(f"Saved {REPORT_PATH}")

# %%
