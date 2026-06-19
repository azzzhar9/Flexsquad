import os

import nibabel as nib
import numpy as np

OUT_NII = "/app/data/derivatives/qsm/sub-1/anat/sub-1_MEGRE_Chimap.nii"


def to_ppm(chi_ppm, mask):
    # The inversion already returns chi in ppm; just mask and cast to float32.
    out = np.asarray(chi_ppm, dtype=np.float32).copy()
    out[mask <= 0] = 0.0
    return out


def save_chimap(chi_ppm, ref_img, path=OUT_NII):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(chi_ppm, ref_img.affine, hdr), path)
    return path
