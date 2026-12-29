import unittest
import numpy as np
from evoquant.portfolio.markowitz import minimum_variance, target_return, tangency, long_only_minimum_variance
class MarkowitzTests(unittest.TestCase):
    s=np.array([[.04,.01],[.01,.09]])
    m=np.array([.06,.12])
    def test_gmv(self): np.testing.assert_allclose(minimum_variance(self.s),[8/11,3/11])
    def test_target(self): np.testing.assert_allclose(target_return(self.m,self.s,.09),[.5,.5])
    def test_tangency(self):
        w=tangency(self.m,self.s,.02); self.assertAlmostEqual(w.sum(),1); np.testing.assert_allclose((self.s@w)/(.04+np.array([0,.06])),np.repeat((self.s@w)[0]/.04,2))
    def test_long_only(self): np.testing.assert_allclose(long_only_minimum_variance(self.s),minimum_variance(self.s),atol=1e-6)
    def test_invalid(self):
        with self.assertRaises(np.linalg.LinAlgError): minimum_variance([[1,2],[2,1]])
    def test_redundant(self):
        with self.assertRaises(ValueError): target_return([.1,.1],self.s,.1)
