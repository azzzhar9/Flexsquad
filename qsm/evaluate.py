"""Compute the eight QSM challenge metrics for a reconstruction vs ground truth.

Usage:
    python evaluate.py <pred.nii> <gt.nii> [labels.nii] [labelmap.json]

labels.nii   (optional) integer structure labels on the same grid as pred/gt.
labelmap.json (optional) maps metric regions to label ids, e.g.
    {"tissue": [1], "blood": [4], "dgm": [10, 11, 12], "calc": [20]}

With no labels, NRMSE / dNRMSE / CalcStreak / Calc Error are computed (the
calcification ROI is derived from GT); the regional metrics report NaN. The
"dgm" ids are also used per-structure for Slope Error.
"""
import json
import sys

import nibabel as nib
import numpy as np

from src.metrics import compute_all


def _mask_from(labels, ids):
    out = np.zeros(labels.shape, dtype=bool)
    for i in ids:
        out |= labels == i
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    pred = np.asarray(nib.load(sys.argv[1]).dataobj, dtype=np.float64)
    gt_img = nib.load(sys.argv[2])
    gt = np.asarray(gt_img.dataobj, dtype=np.float64)
    vox = tuple(float(z) for z in gt_img.header.get_zooms()[:3])

    masks = {}
    if len(sys.argv) > 3:
        labels = np.asarray(nib.load(sys.argv[3]).dataobj).astype(int)
        labelmap = {"tissue": [1], "blood": [4], "dgm": [10, 11, 12, 13], "calc": [20]}
        if len(sys.argv) > 4:
            with open(sys.argv[4], encoding="utf-8") as fh:
                labelmap.update(json.load(fh))
        for key in ("tissue", "blood", "calc"):
            if labelmap.get(key):
                masks[key] = _mask_from(labels, labelmap[key])
        if labelmap.get("dgm"):
            dgm = _mask_from(labels, labelmap["dgm"])
            masks["dgm"] = dgm
            masks["dgm_labels"] = np.where(dgm, labels, 0)

    results = compute_all(pred, gt, vox, masks)
    width = max(len(k) for k in results)
    print("metric".ljust(width), " value")
    for k, v in results.items():
        print(k.ljust(width), " %.4f" % v if np.isfinite(v) else k.ljust(width) + "  n/a (needs labels)")


if __name__ == "__main__":
    main()
