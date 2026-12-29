import unittest
import numpy as np
from evoquant.strategies.pair_selection import bh,cusum,net_exposure
class SelectionTests(unittest.TestCase):
    def test_bh(self):
        np.testing.assert_array_equal(bh([.04,.001,.02,.9]),[False,True,True,False])
    def test_cusum(self):
        self.assertFalse(cusum([0,0,0]).any()); self.assertTrue(cusum([2]*4).any())
    def test_net(self):
        np.testing.assert_allclose(net_exposure([[1,0],[-1,1],[0,-1]],[1,1]),[1,0,-1])
