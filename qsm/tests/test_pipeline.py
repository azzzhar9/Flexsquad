import os
import unittest

import nibabel as nib
import numpy as np

from make_synthetic_data import build as build_synthetic
from src.main import run


class PipelineTests(unittest.TestCase):
    def test_synthetic_reconstruction_shape_and_affine(self):
        build_synthetic()
        root = os.path.join(os.path.dirname(__file__), "..", "data", "sub-1", "anat")
        out = os.path.join(
            os.path.dirname(__file__),
            "..",
            "data",
            "derivatives",
            "qsm",
            "sub-1",
            "anat",
            "sub-1_MEGRE_Chimap_test.nii",
        )
        ref = nib.load(os.path.join(root, "sub-1_echo-1_part-mag_MEGRE.nii"))
        run(root, out)

        pred = nib.load(out)
        chi = np.asarray(pred.dataobj)
        self.assertEqual(chi.shape, ref.shape[:3])
        np.testing.assert_allclose(pred.affine, ref.affine)
        self.assertEqual(chi.dtype, np.float32)
        self.assertTrue(np.any(chi != 0))


if __name__ == "__main__":
    unittest.main()
