import numpy as np
from scipy import ndimage

from .dipole import dipole_kernel, field_from_chi

LAM_PASS1 = 1e-8
LAM_PASS2 = 1e-9
CALC_PPM_CUT = 0.5
ITERS_PASS1 = 25
ITERS_PASS2 = 25
TIK_EPS_PASS1 = 1e-2
TIK_EPS_PASS2 = 1e-2
TIK_EPS_ROI = 1e-4
ROI_LAM = 1e-10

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


def invert_tikhonov(local_field, D, mask, eps):
    chi = np.real(np.fft.ifftn(np.fft.fftn(local_field) * (D / (D * D + eps)))) * mask
    return chi


def polish_tv(chi, local_field, D, mask, snr_w, lam, iters, step):
    w = snr_w * mask
    for _ in range(iters):
        pred = field_from_chi(chi, D)
        resid = (local_field - pred) * w
        g_data = np.real(np.fft.ifftn(np.fft.fftn(resid) * D))
        chi = (chi + step * (g_data - lam * tv_grad(chi))) * mask
    return chi


def calc_roi(chi_ppm, mask):
    m = mask > 0
    if not np.any(m):
        return np.zeros_like(chi_ppm, dtype=np.float32)
    abs_chi = np.abs(chi_ppm)
    cut = max(CALC_PPM_CUT, float(np.percentile(abs_chi[m], 99.0)))
    hot = (abs_chi > cut) & m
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

    chi1 = invert_tikhonov(local_field, D, mask, TIK_EPS_PASS1)
    chi1 = polish_tv(chi1, local_field, D, mask, snr_w, LAM_PASS1, ITERS_PASS1, step=0.02)

    chi_ppm1 = chi1 * 1e6
    roi = calc_roi(chi_ppm1, mask)
    if np.any(roi):
        chi_roi = invert_tikhonov(local_field * roi, D, mask, TIK_EPS_ROI)
        chi_roi = polish_tv(chi_roi, local_field * roi, D, mask, roi, ROI_LAM, 15, step=0.03)
        chi1 = chi1 * (1.0 - roi) + chi_roi * roi

    b1 = field_from_chi(chi1, D)
    resid = (local_field - b1) * mask
    chi2 = invert_tikhonov(resid, D, mask, TIK_EPS_PASS2)
    chi2 = polish_tv(chi2, resid, D, mask, snr_w, LAM_PASS2, ITERS_PASS2, step=0.015)

    chi_ppm = (chi1 + chi2) * 1e6 * mask

    if AUTO_SIGN_FROM_CALC and np.any(roi) and float(np.mean(chi_ppm[roi > 0])) > 0.0:
        chi_ppm = -chi_ppm
    return chi_ppm
