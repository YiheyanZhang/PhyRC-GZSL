import unittest

import numpy as np

from generate_houston_classification_map import select_main_panels


class ClassificationMapLayoutTest(unittest.TestCase):
    def test_houston_main_figure_keeps_only_diagnostic_methods(self):
        gt = np.zeros((1, 1), dtype=np.int64)
        maps = {
            name: np.full((1, 1), index, dtype=np.int64)
            for index, name in enumerate(
                ("ESZSL", "SAE", "CADA-VAE", "CE-GZSL", "DGZ", "GenZSL", "PhyRC"),
                start=1,
            )
        }

        panels = select_main_panels(gt, maps)

        self.assertEqual(
            [name for name, _ in panels],
            ["Ground Truth", "CE-GZSL", "GenZSL", "DGZ", "PhyRC"],
        )


if __name__ == "__main__":
    unittest.main()
