import unittest
import numpy as np
from evoquant.strategies.scoring import (composite, sector_neutral, turnover,
                                         winsorize, zscore_panel)


class ScoringTests(unittest.TestCase):
    def test_winsorize_clips_outliers(self):
        x = np.array([[1.0], [2.0], [3.0], [4.0], [100.0]])
        out = winsorize(x, 0.0, 0.8)
        self.assertLess(out[-1, 0], 100.0)
        self.assertAlmostEqual(out[0, 0], 1.0)

    def test_zscore_standardises(self):
        rng = np.random.default_rng(1)
        x = rng.normal(5, 2, (50, 4))
        z = zscore_panel(x)
        np.testing.assert_allclose(np.nanmean(z, axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.nanstd(z, axis=0), 1.0, atol=1e-12)

    def test_composite_average_of_signs(self):
        x = np.array([[1.0], [2.0], [3.0]])
        y = np.array([[1.0], [2.0], [4.0]])
        c = composite([x, y])
        self.assertGreater(float(c[2, 0]), 0.0)
        self.assertLess(float(c[0, 0]), 0.0)
        self.assertLess(float(c[0, 0]), float(c[1, 0]))
        self.assertLess(float(c[1, 0]), float(c[2, 0]))

    def test_sector_neutral_removes_means(self):
        scores = np.array([[1.0], [2.0], [10.0], [20.0]])
        sectors = np.array([0, 0, 1, 1])
        out = sector_neutral(scores, sectors)
        self.assertAlmostEqual(float(out[:2, 0].mean()), 0.0, places=12)
        self.assertAlmostEqual(float(out[2:, 0].mean()), 0.0, places=12)

    def test_sector_neutral_invalid(self):
        with self.assertRaises(ValueError):
            sector_neutral(np.zeros((3, 2)), np.zeros(2))

    def test_turnover(self):
        w = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
        self.assertAlmostEqual(turnover(w), 1.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            zscore_panel(np.zeros(5))
        with self.assertRaises(ValueError):
            composite([])
        with self.assertRaises(ValueError):
            winsorize(np.zeros((2, 2)), 0.5, 0.2)


if __name__ == "__main__":
    unittest.main()
