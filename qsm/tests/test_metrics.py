import unittest

import numpy as np

from src.metrics import calc_error, compute_all, dnrmse, nrmse, slope_error


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.shape = (16, 16, 8)
        self.vox = (1.0, 1.0, 1.0)
        self.gt = np.zeros(self.shape, dtype=np.float64)
        self.gt[2:14, 2:14, 2:6] = 0.05
        self.gt[6:10, 6:10, 3:5] = -0.8  # calc-like blob

    def test_nrmse_zero_on_perfect_match(self):
        m = self.gt != 0
        self.assertAlmostEqual(nrmse(self.gt, self.gt, m), 0.0)

    def test_dnrmse_zero_on_perfect_match(self):
        m = self.gt != 0
        self.assertAlmostEqual(dnrmse(self.gt, self.gt, m), 0.0)

    def test_slope_error_zero_when_structures_match(self):
        labels = np.zeros(self.shape, dtype=np.int16)
        labels[4:6, 4:6, 3:5] = 10
        labels[8:10, 8:10, 3:5] = 11
        pred = self.gt.copy()
        pred[labels == 10] = 0.10
        pred[labels == 11] = 0.20
        gt = pred.copy()
        self.assertAlmostEqual(slope_error(pred, gt, labels), 0.0)

    def test_calc_error_zero_on_matching_moment(self):
        roi = np.zeros(self.shape, dtype=bool)
        roi[6:10, 6:10, 3:5] = True
        pred = self.gt.copy()
        self.assertAlmostEqual(calc_error(pred, self.gt, roi, self.vox), 0.0)

    def test_compute_all_brain_metrics_finite(self):
        pred = self.gt.copy()
        out = compute_all(pred, self.gt, self.vox)
        for key in ("NRMSE", "dNRMSE", "CalcStreak", "CalcError"):
            self.assertTrue(np.isfinite(out[key]), msg=key)


if __name__ == "__main__":
    unittest.main()
