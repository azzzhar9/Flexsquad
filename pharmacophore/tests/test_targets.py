import os
import unittest

from src.targets import load_targets


class TargetLoaderTests(unittest.TestCase):
    def test_loads_five_targets_in_order(self):
        path = os.path.join(os.path.dirname(__file__), "..", "data", "targets.json")
        targets = load_targets(path)
        self.assertEqual(len(targets), 5)
        self.assertEqual([t.name for t in targets], [f"target_{i}" for i in range(1, 6)])

    def test_caffeine_has_donor_site(self):
        path = os.path.join(os.path.dirname(__file__), "..", "data", "targets.json")
        targets = load_targets(path)
        t2 = targets[1]
        self.assertEqual(t2.name, "target_2")
        families = [s.family for s in t2.sites]
        self.assertIn("Donor", families)


if __name__ == "__main__":
    unittest.main()
