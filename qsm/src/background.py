import numpy as np
from scipy import ndimage

VSHARP_RADII_MM = list(range(1, 26))


def remove_background_vsharp(field, mask, vox_mm):
    # Standard V-SHARP: each voxel keeps the background-subtracted field from
    # the smallest radius at which it is still inside the eroded mask.
    dv = min(vox_mm)
    work = mask > 0
    tissue = np.zeros_like(field)
    inner = np.zeros_like(field, dtype=bool)

    for r_mm in VSHARP_RADII_MM:
        if not work.any():
            break
        sig = max(r_mm / dv / 2.355, 0.5)
        num = ndimage.gaussian_filter(field * work, sigma=sig)
        den = ndimage.gaussian_filter(work.astype(float), sigma=sig)
        bg = num / np.maximum(den, 1e-6)
        tissue = np.where(work, (field - bg) * work, tissue)
        if r_mm <= 3:
            inner = work.copy()
        step = max(1, int(round(r_mm / dv / 4.0)))
        work = ndimage.binary_erosion(work, iterations=step)

    if not inner.any():
        inner = mask > 0
    return (tissue * inner).astype(np.float64), inner.astype(np.float32)
