"""Extract bilateral thalamus, putamen and pallidum volumes and pooled median qT1.

The main analyses identified thalamus, putamen and pallidum volumes to have the strongest
associations with motor impairments. However, the pre-defined subcortical GM metastructure also
included several other regions with very low and non-significant effect sizes, such as the
hippocampus and the amygdala. For posthoc analysis, the current script created new a deep
subcortical GM mask and re-extracted the relative volume and qT1 for this meta-region.

Outputs:
    - long-format csv table of measures
    - Extraction summary and quality control txt

"""

# %%
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from tqdm import tqdm

from mld_mri_stats.config import DATA_MASTER_DIR, NOT_AVAILABLE, TEMPORARY_DATA_DIR
from mld_mri_stats.feature_extraction import extract_roi_quantile
from mld_mri_stats.utils import Cols, PathCols, load_nifti

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_PATH = SCRIPT_PATH.parent.parent
REFERENCE_PATH = PROJECT_PATH / "a_document_sample_reference.csv"
OUTPUT_PATH = SCRIPT_PATH.with_suffix(".csv")
REPORT_PATH = SCRIPT_PATH.with_name(f"{SCRIPT_PATH.stem}_report.txt")

# Left and right thalamus, putamen and pallidum.
ROI_IDS = [10, 12, 13, 49, 51, 52]
REGION = "Thalamus_Putamen_Pallidum_GM"


# %%
def same_grid(image, reference) -> bool:
    """Check voxel grid and physical geometry."""
    return image.shape == reference.shape and np.allclose(
        image.affine, reference.affine, atol=1e-4, rtol=0
    )


# %%
df = pd.read_csv(
    REFERENCE_PATH,
    sep=";",
    keep_default_na=False,
    na_values=[NOT_AVAILABLE, ""],
    dtype={Cols.SUBJECT_ID: str, Cols.SESSION_ID: str},
)

results = []
issues = []

for _, session in tqdm(
    df.iterrows(), total=len(df), desc="Extracting selected deep GM"
):
    base = f"sub-{session[Cols.SUBJECT_ID]}_ses-{session[Cols.SESSION_ID]}"
    seg_path = TEMPORARY_DATA_DIR / "synthseg" / f"{base}_synthseg_labels.nii.gz"
    qt1_path = DATA_MASTER_DIR / session[PathCols.QT1]

    # Volumetry in native SynthSeg space.
    seg_img = load_nifti(seg_path, canonical=False)
    seg = np.asarray(seg_img.dataobj, dtype=np.int32)
    mask = np.isin(seg, ROI_IDS)
    n_voxels = int(np.count_nonzero(mask))
    tiv_voxels = int(np.count_nonzero(seg))
    voxel_ml = float(np.prod(seg_img.header.get_zooms()[:3]) / 1000)

    # Resample qT1 by physical geometry only, as in the main extraction script.
    qt1_img = load_nifti(qt1_path, canonical=False)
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

    qt1 = qt1_img.get_fdata(dtype=np.float32)
    qt1[qt1 <= 0] = np.nan

    # Calculate the median across all voxels of the six regions jointly.
    n_invalid = int(np.count_nonzero(~np.isfinite(qt1[mask])))
    if n_invalid:
        issues.append(f"{base}: qT1: {n_invalid}/{n_voxels} non-finite voxels")

    results.append(
        {
            Cols.SUBJECT_ID: session[Cols.SUBJECT_ID],
            Cols.SESSION_ID: session[Cols.SESSION_ID],
            "Region": REGION,
            "Region_ID": pd.NA,
            "Structure": "Thalamus_Putamen_Pallidum",
            "Tissue": "GM",
            "Hemisphere": "Bilateral",
            "Level": "Metastructure",
            "TIV_ml": tiv_voxels * voxel_ml,
            "Volume_ml": n_voxels * voxel_ml,
            "Volume_rel": 100 * n_voxels / tiv_voxels,
            "FA": np.nan,
            "FOD_integral": np.nan,
            "qT1": extract_roi_quantile(qt1, mask),
        }
    )

# %%
output = pd.DataFrame(results)
output["Region_ID"] = output["Region_ID"].astype("Int64")
output.to_csv(OUTPUT_PATH, sep=";", index=False, na_rep=NOT_AVAILABLE)

report = [
    "Selected deep GM feature extraction",
    f"Region: {REGION}",
    f"Included FreeSurfer labels: {ROI_IDS}",
    f"Subjects: {df[Cols.SUBJECT_ID].nunique()}",
    f"Sessions: {len(df)}",
    f"Output rows: {len(output)}",
    "Relative volume: percentage of all nonzero SynthSeg voxels.",
    "qT1: median across pooled voxels of all six regions, in original units.",
    f"Nonmissing qT1: {output['qT1'].notna().sum()} / {len(output)}",
    "",
    f"QC observations: {len(issues)}",
    *(issues or ["None"]),
]
REPORT_PATH.write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"Saved {OUTPUT_PATH}")
print(f"Saved {REPORT_PATH}")

# %%
