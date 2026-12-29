import unittest
import numpy as np
from evoquant.portfolio.regularized import shrink_covariance,regularized_gmv
class TestRegularized(unittest.TestCase):
    def test_singular(self):
        x=np.random.default_rng(42).normal(size=(5,10))
        self.assertGreater(np.linalg.eigvalsh(shrink_covariance(x,.2))[0],0)
        self.assertAlmostEqual(regularized_gmv(x,.2).sum(),1)
    def test_identity(self):
        x=np.arange(20).reshape(5,4)
        np.testing.assert_allclose(regularized_gmv(x,1),np.ones(4)/4)
    def test_invalid(self):
        with self.assertRaises(ValueError): shrink_covariance([[1,2],[1,2]],.2)
