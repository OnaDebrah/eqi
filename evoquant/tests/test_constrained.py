import unittest
import numpy as np
from evoquant.portfolio.constrained import allocate
class AllocationTests(unittest.TestCase):
    def test_equal(self): np.testing.assert_allclose(allocate([0,0],np.eye(2),[.5,.5]),[.5,.5],atol=1e-7)
    def test_turnover(self): np.testing.assert_allclose(allocate([2,0],np.eye(2),[.5,.5],turnover=.2),[.6,.4],atol=1e-7)
    def test_no_trade(self): np.testing.assert_allclose(allocate([2,0],np.eye(2),[.5,.5],cost=2),[.5,.5],atol=1e-7)
