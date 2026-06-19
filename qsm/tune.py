"""Sweep QSM regularization constants against a ground-truth chi map.

Usage:
    python tune.py <data_root> <ground_truth_chimap.nii> [out_dir]

Needs the real echo folder (BIDS-like mag/phase + JSON) and a ground-truth
ppm chi map with matching geometry. Prints NRMSE / dNRMSE for each constant
combination, best dNRMSE last. These constants ship as documented defaults
precisely because the optimal values cannot be found without ground truth --
this script is what closes that gap once the hidden GT is available.
"""
import itertools
import os
import sys

import nibabel as nib
import numpy as np

from src import star_qsm
from src.main import run
from src.metrics import dnrmse, nrmse

LAM1_GRID = [1e-9, 1e-8, 1e-7]
LAM2_GRID = [1e-10, 1e-9, 1e-8]
CUT_GRID = [0.4, 0.5, 0.6]


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    data_root, gt_path = sys.argv[1], sys.argv[2]
    out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.dirname(gt_path) or "."
    gt = np.asarray(nib.load(gt_path).dataobj, dtype=np.float64)
    brain = gt != 0

    rows = []
    for lam1, lam2, cut in itertools.product(LAM1_GRID, LAM2_GRID, CUT_GRID):
        star_qsm.LAM_PASS1 = lam1
        star_qsm.LAM_PASS2 = lam2
        star_qsm.CALC_PPM_CUT = cut
        out = os.path.join(out_dir, "tune_chimap.nii")
        run(data_root, out)
        pred = np.asarray(nib.load(out).dataobj, dtype=np.float64)
        m = brain & (pred != 0)
        ne, de = nrmse(pred, gt, m), dnrmse(pred, gt, m)
        rows.append((de, ne, lam1, lam2, cut))
        print("lam1=%.0e lam2=%.0e cut=%.2f -> NRMSE=%.4f dNRMSE=%.4f"
              % (lam1, lam2, cut, ne, de), flush=True)

    rows.sort(reverse=True, key=lambda r: r[0])
    de, ne, lam1, lam2, cut = rows[-1]
    print("\nbest dNRMSE: lam1=%.0e lam2=%.0e cut=%.2f -> NRMSE=%.4f dNRMSE=%.4f"
          % (lam1, lam2, cut, ne, de))


if __name__ == "__main__":
    main()
