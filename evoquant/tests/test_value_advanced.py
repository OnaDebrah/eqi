import unittest
import numpy as np
from evoquant.strategies.value_advanced import *
class AdvancedValue(unittest.TestCase):
    def test_residual(self):
        self.assertAlmostEqual(residual_income(100,[12],[5],.1), (5+107)/1.1)
    def test_reverse(self):
        self.assertAlmostEqual(reverse_growth(100,6,.09),.03)
    def test_robust(self):
        np.testing.assert_array_equal(robust_z([1,1,1]),[0,0,0])
        self.assertEqual(robust_z([0,1,2,3,100])[-1],3)
    def test_posterior(self):
        np.testing.assert_allclose(posterior_log_value(0,1,2,3),[.5,.75])
    def test_invalid(self):
        with self.assertRaises(ValueError): reverse_growth(0,1,.1)
