import unittest
import numpy as np
from evoquant.probability import *
class ProbabilityTests(unittest.TestCase):
    def test_tail(self): self.assertGreater(normal_tail(10),0)
    def test_inverse(self): self.assertAlmostEqual(normal_tail(normal_quantile(.99)),.01)
    def test_es(self): self.assertAlmostEqual(empirical_es([1,2,3,4],.625), (4+.5*3)/1.5)
    def test_gpd(self): self.assertAlmostEqual(gpd_quantile(.9,2,0),2*np.log(10))
    def test_limit(self): self.assertAlmostEqual(gpd_quantile(.9,2,1e-10),2*np.log(10),places=7)
    def test_moments(self): np.testing.assert_allclose(online_moments([1,2,3]),[2,1])
    def test_invalid(self):
        with self.assertRaises(ValueError): empirical_es([1],1)
