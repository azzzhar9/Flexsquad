import math
import unittest

from rdkit import Chem
from rdkit.Chem import AllChem

from src.scoring import (
    CLASH_MARGIN,
    GAUSS_SIGMA,
    gaussian_score,
    grader_clashes,
    hits_exclusion,
    pose_clashes,
)
from src.targets import Exclusion, Site


class ScoringTests(unittest.TestCase):
    def test_gaussian_at_zero_distance(self):
        sites = [Site("Acceptor", 0.0, 0.0, 0.0, 2.0)]
        tags = {0: ("Acceptor",)}
        score = gaussian_score({0: (0.0, 0.0, 0.0)}, sites, tags)
        self.assertAlmostEqual(score, 2.0)

    def test_unmatched_site_contributes_zero(self):
        sites = [
            Site("Donor", 0.0, 0.0, 0.0, 1.4),
            Site("Acceptor", 3.0, 0.0, 0.0, 1.0),
        ]
        tags = {0: ("Acceptor",)}
        score = gaussian_score({0: (3.0, 0.0, 0.0)}, sites, tags)
        self.assertAlmostEqual(score, 1.0)

    def test_gaussian_falls_off_with_distance(self):
        sites = [Site("Hydrophobe", 0.0, 0.0, 0.0, 1.0)]
        tags = {0: ("Hydrophobe",)}
        d = 2.5
        score = gaussian_score({0: (d, 0.0, 0.0)}, sites, tags)
        expected = math.exp(-((d / GAUSS_SIGMA) ** 2))
        self.assertAlmostEqual(score, expected, places=6)

    def test_pose_clashes_inside_exclusion(self):
        mol = Chem.MolFromSmiles("C")
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=1)
        exclusions = [Exclusion(0.0, 0.0, 0.0, 1.2)]
        self.assertTrue(pose_clashes(mol, 0, exclusions))

    def test_internal_margin_stricter_than_grader(self):
        vol = Exclusion(0.0, 0.0, 0.0, 1.2)
        pos = (1.105, 0.0, 0.0)
        self.assertFalse(hits_exclusion(pos, vol, margin=0.0))
        self.assertTrue(hits_exclusion(pos, vol, margin=CLASH_MARGIN))

    def test_pose_clashes_clear_when_far(self):
        mol = Chem.MolFromSmiles("C")
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=1)
        conf = mol.GetConformer(0)
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, (10.0, 10.0, 10.0))
        exclusions = [Exclusion(0.0, 0.0, 0.0, 1.2)]
        self.assertFalse(pose_clashes(mol, 0, exclusions))


if __name__ == "__main__":
    unittest.main()
