import unittest
import numpy as np
from evoquant.efficiency import variance_ratio, ljung_box, runs, holm
class EfficiencyTest(unittest.TestCase):
    def test_vr(self):
        self.assertAlmostEqual(variance_ratio([1,2,3,4,5],2)[0],5/3)
        self.assertEqual(variance_ratio([1,-1]*3,2)[0],0)
    def test_invariance(self):
        x=np.random.default_rng(42).normal(size=100)
        np.testing.assert_allclose(variance_ratio(x,5),variance_ratio(3*x+2,5))
    def test_runs(self):
        self.assertEqual(runs([1,-1,1,-1,1,-1])[0],6)
    def test_holm(self):
        np.testing.assert_allclose(holm([.04,.01,.03]),[.06,.03,.06])
    def test_invalid(self):
        with self.assertRaises(ValueError): variance_ratio([1,1,1],2)
        with self.assertRaises(ValueError): ljung_box([1,2,3],3)
    def test_lb(self):
        from statsmodels.stats.diagnostic import acorr_ljungbox
        x=np.random.default_rng(9).normal(size=100)
        np.testing.assert_allclose(ljung_box(x,5),acorr_ljungbox(x,lags=[5]).iloc[0].values)
