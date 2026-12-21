"""Remap segmentation labels to consecutive integers for visualisation."""

# %%

import nibabel as nib
import numpy as np

from mld_mri_stats.config import TEMPORARY_DATA_DIR

FOLDER = TEMPORARY_DATA_DIR / "example_segmentation_niis"

for path in FOLDER.glob("*.nii.gz"):
    if path.name.endswith("_rescaled.nii.gz"):
        continue

    img = nib.load(path)
    data = np.asarray(img.dataobj)  # pyright: ignore[reportAttributeAccessIssue]

    _, inverse = np.unique(data, return_inverse=True)
    rescaled = inverse.reshape(data.shape).astype(np.int32)

    out = nib.Nifti1Image(rescaled, img.affine, img.header.copy())  # type: ignore
    out.set_data_dtype(np.int32)

    nib.save(out, path.with_name(path.name.replace(".nii.gz", "_rescaled.nii.gz")))

# %%
