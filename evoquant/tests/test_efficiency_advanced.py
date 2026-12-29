import unittest
import numpy as np
from evoquant.efficiency_advanced import hac,moment_test
class Advanced(unittest.TestCase):
    def test_zero_lag(self):
        np.testing.assert_allclose(hac([1,2,3],0),[[2/3]])
    def test_bartlett(self):
        np.testing.assert_allclose(hac([1,2,3,4],1),[[1.5625]])
    def test_zero_mean(self):
        self.assertEqual(moment_test([-1,1,-1,1],0),(0.,1.))
    def test_singular(self):
        with self.assertRaises(ValueError): moment_test([[1,1],[2,2],[3,3]],0)
    def test_invalid(self):
        with self.assertRaises(ValueError): hac([1,2],2)
