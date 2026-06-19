import numpy as np
from scipy import ndimage


def brain_mask(mag_stack):
    avg = np.mean(mag_stack, axis=-1)
    vals = avg[avg > 0]
    if vals.size == 0:
        raise ValueError("empty magnitude image")

    thr = np.percentile(vals, 35)
    m = avg > thr
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_erosion(m, iterations=1)
    m = ndimage.binary_dilation(m, iterations=1)
    return m.astype(np.float32)
