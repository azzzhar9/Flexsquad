"""Local computation of the eight QSM challenge metrics.

These mirror the challenge's scoring so a reconstruction can be assessed as soon
as a ground-truth chi map (and, for the regional metrics, structure labels) is
available. NRMSE / dNRMSE / CalcStreak / Calc Error need only pred + GT; the
calcification ROI is derived from GT when not supplied. dNRMSE_Tissue/Blood/DGM
and Slope Error additionally need region masks/labels.

All metrics: lower is better, 0 is perfect (Slope Error is |1 - slope|).
"""
import numpy as np
from scipy import ndimage


def _brain(gt):
    return np.isfinite(gt) & (gt != 0)


def _detrend(pred, gt, m):
    # Best linear scale/offset (a*pred + b) fit to gt over the region m.
    p = pred[m]
    coef = np.linalg.lstsq(np.vstack([p, np.ones_like(p)]).T, gt[m], rcond=None)[0]
    return coef[0] * pred + coef[1]


def nrmse(pred, gt, m):
    if not np.any(m):
        return float("nan")
    return float(np.linalg.norm((pred - gt)[m]) / max(np.linalg.norm(gt[m]), 1e-12))


def dnrmse(pred, gt, m):
    if not np.any(m):
        return float("nan")
    return nrmse(_detrend(pred, gt, m), gt, m)


def calc_roi(gt, mask, cut=0.5):
    hot = (np.abs(gt) > cut) & mask
    if not hot.any():
        return hot
    lbl, n = ndimage.label(hot)
    sizes = ndimage.sum(hot, lbl, range(1, n + 1))
    return lbl == int(np.argmax(sizes)) + 1


def calc_error(pred, gt, roi, vox_mm):
    # Moment = volume x mean susceptibility = voxel_volume * sum(chi) over ROI.
    if not roi.any():
        return float("nan")
    vv = float(np.prod(vox_mm))
    m_gt = vv * float(gt[roi].sum())
    m_pred = vv * float(pred[roi].sum())
    return float(abs(m_pred - m_gt) / max(abs(m_gt), 1e-12))


def calc_streak(pred, gt, roi, mask, vox_mm, rim_mm=4.0):
    # Residual scatter in a rim around the calcification after removing a linear
    # spatial trend, normalised by calcification strength. Captures streaking.
    if not roi.any():
        return float("nan")
    r = max(int(round(rim_mm / min(vox_mm))), 1)
    rim = ndimage.binary_dilation(roi, iterations=r)
    rim &= ~ndimage.binary_dilation(roi, iterations=1)
    rim &= mask
    if not rim.any():
        return float("nan")
    idx = np.array(np.nonzero(rim), dtype=float).T
    vals = pred[rim]
    A = np.column_stack([idx, np.ones(len(idx))])
    resid = vals - A @ np.linalg.lstsq(A, vals, rcond=None)[0]
    strength = abs(float(gt[roi].mean()))
    return float(np.std(resid) / max(strength, 1e-12))


def slope_error(pred, gt, dgm_labels):
    # Fit predicted structure means vs true structure means across deep-GM
    # nuclei; |1 - slope| measures whether relative contrast is preserved.
    labs = [int(l) for l in np.unique(dgm_labels) if l != 0]
    if len(labs) < 2:
        return float("nan")
    tm = np.array([gt[dgm_labels == l].mean() for l in labs])
    pm = np.array([pred[dgm_labels == l].mean() for l in labs])
    return float(abs(1.0 - np.polyfit(tm, pm, 1)[0]))


def compute_all(pred, gt, vox_mm, masks=None):
    masks = masks or {}
    brain = masks.get("brain")
    if brain is None:
        brain = _brain(gt)
    brain = brain & (pred != 0)

    out = {
        "NRMSE": nrmse(pred, gt, brain),
        "dNRMSE": dnrmse(pred, gt, brain),
    }
    for key, name in [("tissue", "dNRMSE_Tissue"), ("blood", "dNRMSE_Blood"), ("dgm", "dNRMSE_DGM")]:
        msk = masks.get(key)
        out[name] = dnrmse(pred, gt, (msk > 0) & brain) if msk is not None else float("nan")

    dgm_lab = masks.get("dgm_labels")
    out["SlopeError"] = slope_error(pred, gt, dgm_lab) if dgm_lab is not None else float("nan")

    roi = masks.get("calc")
    roi = (roi > 0) if roi is not None else calc_roi(gt, brain)
    out["CalcStreak"] = calc_streak(pred, gt, roi, brain, vox_mm)
    out["CalcError"] = calc_error(pred, gt, roi, vox_mm)
    return out
