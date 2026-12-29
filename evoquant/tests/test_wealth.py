import unittest
import numpy as np
from evoquant.wealth import wealth
class WealthTest(unittest.TestCase):
    def test_hold(self):
        v,_,_=wealth([[.2,0],[0,.2]],[.5,.5]); self.assertAlmostEqual(v[-1],1.2)
    def test_rebalance(self):
        v,_,_=wealth([[.2,0],[0,.2]],[.5,.5],1); self.assertAlmostEqual(v[-1],1.21)
    def test_cost_real(self):
        v,r,t=wealth([[.2,0],[0,.2]],[.5,.5],1,.01,[.01,.01]); self.assertAlmostEqual(r[-1],v[-1]/1.01**2); self.assertGreater(t[1],0); self.assertLess(v[-1],1.21)
    def test_invalid(self):
        with self.assertRaises(ValueError): wealth([[-1,0]],[.5,.5])
