import unittest
import numpy as np
from evoquant.multifactor import (six_portfolio_factors, value_weighted_return,
                                  attributed_returns)
from evoquant.factors import factor_fit


class TestMultifactor(unittest.TestCase):
    def test_six_legs_and_cash_invariance(self):
        r = np.array([1., 2., 4., 0., 1., 2.])
        np.testing.assert_allclose(six_portfolio_factors(r), [4/3, 2.5])
        np.testing.assert_allclose(six_portfolio_factors(r+7), [4/3, 2.5])
        for bad in ([1, 2], [1, 2, 3, 4, 5, np.nan]):
            with self.assertRaises(ValueError):
                six_portfolio_factors(bad)

    def test_weights_and_scale(self):
        self.assertAlmostEqual(value_weighted_return([.1, -.02], [1, 3]), .01)
        self.assertAlmostEqual(value_weighted_return([.1, -.02], [1e300, 3e300]), .01)
        with self.assertRaises(ValueError):
            value_weighted_return([.1, .2], [0, 3])

    def test_fit_and_rotation(self):
        rng = np.random.default_rng(17)
        f = rng.normal(size=(100, 3))
        b = np.array([[1., 2., 0.], [0., -.5, 1.]])
        a = np.array([.1, -.2])
        y = attributed_returns(a, b, f)
        aa, bb, e = factor_fit(f, y)
        np.testing.assert_allclose(aa, a, atol=1e-12)
        np.testing.assert_allclose(bb, b, atol=1e-12)
        np.testing.assert_allclose(e, 0, atol=1e-12)
        rotation = np.array([[1., .3, 0], [0, 1, .2], [0, 0, 2.]])
        ar, br, _ = factor_fit(f@rotation, y)
        np.testing.assert_allclose(attributed_returns(ar, br, f@rotation), y,
                                   atol=1e-12)
        with self.assertRaises(ValueError):
            attributed_returns([0], b, f)
