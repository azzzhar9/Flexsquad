import numpy as np
from scipy import ndimage

VSHARP_RADII_MM = list(range(1, 26))


def remove_background_vsharp(field, mask, vox_mm):
    # gaussian ball ~= spherical mean; good enough without FSL. At each radius
    # subtract the masked local mean, then erode the support. Voxels that drop
    # out of the support retain their value from the last radius that still fit
    # around them (the "variable radius" in V-SHARP) -- they must NOT be zeroed,
    # or the whole field collapses once the mask erodes away.
    work = mask > 0
    keep = work.copy()
    local = field * work
    dv = min(vox_mm)

    for r_mm in VSHARP_RADII_MM:
        if not work.any():
            break
        sig = max(r_mm / dv / 2.355, 0.5)
        num = ndimage.gaussian_filter(local * work, sigma=sig)
        den = ndimage.gaussian_filter(work.astype(float), sigma=sig)
        smoothed = num / np.maximum(den, 1e-6)
        local = np.where(work, local - smoothed, local)

        step = max(1, int(round(r_mm / dv / 4.0)))
        work = ndimage.binary_erosion(work, iterations=step)
        if r_mm <= 3:
            keep = work.copy()

    return (local * keep).astype(np.float64), keep.astype(np.float32)
