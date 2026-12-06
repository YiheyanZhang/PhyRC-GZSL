import unittest

import numpy as np


class ClassificationMapTests(unittest.TestCase):
    def test_prediction_map_preserves_background_and_raster_order(self):
        from generate_paviau_classification_map import build_prediction_map

        gt = np.array([[0, 1, 2], [3, 0, 1]])
        result = build_prediction_map(gt, [3, 2, 1, 2])

        np.testing.assert_array_equal(result, [[0, 3, 2], [1, 0, 2]])


if __name__ == "__main__":
    unittest.main()
