import numpy as np
from scipy import ndimage

from .dipole import dipole_kernel, field_from_chi

# tweak on real 7T data if scores are off
LAM_PASS1 = 5e-4
LAM_PASS2 = 5e-5
CALC_PPM_CUT = 0.5
ITERS_PASS1 = 150
ITERS_PASS2 = 200
ROI_LAM = 1e-6

# Resolve the absolute sign from physics rather than the (unknown) scanner
# phase convention: the calcification is diamagnetic (chi < 0) and is the
# dominant strong source, so flip the map if it reconstructs positive.
AUTO_SIGN_FROM_CALC = True


def tv_grad(chi):
    gx = np.zeros_like(chi)
    gy = np.zeros_like(chi)
    gz = np.zeros_like(chi)
    gx[:-1] = chi[1:] - chi[:-1]
    gy[:, :-1] = chi[:, 1:] - chi[:, :-1]
    gz[:, :, :-1] = chi[:, :, 1:] - chi[:, :, :-1]
    n = np.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)
    gx /= n
    gy /= n
    gz /= n

    div = np.zeros_like(chi)
    div[1:] -= gx[:-1]
    div[:-1] += gx[:-1]
    div[:, 1:] -= gy[:, :-1]
    div[:, :-1] += gy[:, :-1]
    div[:, :, 1:] -= gz[:, :, :-1]
    div[:, :, :-1] += gz[:, :, :-1]
    return div


def invert_tv(local_field, D, mask, snr_w, lam, iters, step=0.15):
    w = snr_w * mask
    # Tikhonov direct inversion as a full-amplitude starting point. Gradient
    # descent from zero leaves the magic-angle (D->0) k-space components far
    # short, so chi -- and the calcification amplitude in particular -- would
    # stay an order of magnitude too low. TV iterations then clean up streaks.
    chi = np.real(np.fft.ifftn(np.fft.fftn(local_field) * (D / (D * D + 1e-2)))) * mask
    for _ in range(iters):
        pred = field_from_chi(chi, D)
        resid = (local_field - pred) * w
        g_data = np.real(np.fft.ifftn(np.fft.fftn(resid) * D))
        chi += step * (g_data - lam * tv_grad(chi))
        chi *= mask
    return chi


def calc_roi(chi_ppm, mask):
    hot = (np.abs(chi_ppm) > CALC_PPM_CUT) & (mask > 0)
    if not np.any(hot):
        return hot.astype(np.float32)
    lbl, n = ndimage.label(hot)
    if n == 0:
        return hot.astype(np.float32)
    sizes = ndimage.sum(hot, lbl, range(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    return (lbl == keep).astype(np.float32)


def star_reconstruct(local_field, mask, mag_avg, vox_mm, b0_dir=(0.0, 0.0, 1.0)):
    D = dipole_kernel(local_field.shape, vox_mm, b0_dir)
    snr_w = mag_avg / max(float(np.max(mag_avg)), 1e-6)
    # The raw local field is a dimensionless ~1e-7 fraction. Invert in ppm so
    # the TV weights (LAM_PASS1/2, ~5e-4) sit at a sane ratio to the data term;
    # left in fraction units the penalty dominates and drives chi to zero.
    field_ppm = local_field * 1e6

    chi1 = invert_tv(field_ppm, D, mask, snr_w, LAM_PASS1, ITERS_PASS1)
    roi = calc_roi(chi1, mask)
    if np.any(roi):
        chi_roi = invert_tv(field_ppm * roi, D, mask, roi, ROI_LAM, 40, step=0.2)
        chi1 = chi1 * (1.0 - roi) + chi_roi * roi

    b1 = field_from_chi(chi1, D)
    chi2 = invert_tv((field_ppm - b1) * mask, D, mask, snr_w, LAM_PASS2, ITERS_PASS2, step=0.12)
    chi = (chi1 + chi2) * mask

    if AUTO_SIGN_FROM_CALC and np.any(roi) and float(np.mean(chi[roi > 0])) > 0.0:
        chi = -chi
    return chi
