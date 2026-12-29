import unittest
import numpy as np
from evoquant.strategies.behaviour_advanced import cumulative_prospect, clearing_market

class BehaviourAdvanced(unittest.TestCase):
    def test_linear(self):
        self.assertAlmostEqual(cumulative_prospect([4,-2,0],[.3,.5,.2],1,1,1,1,1),.2)
    def test_split(self):
        self.assertAlmostEqual(cumulative_prospect([2,2,-1],[.2,.3,.5]),cumulative_prospect([2,-1],[.5,.5]))
    def test_invalid(self):
        with self.assertRaises(ValueError): cumulative_prospect([1],[.5])
    def test_clear(self):
        f,p=clearing_market([1,0,0]); np.testing.assert_allclose(p,[.5,.75,.875])
    def test_prefix(self):
        np.testing.assert_allclose(clearing_market([1,2],.5)[1],clearing_market([1,2,3],.5)[1][:2])
