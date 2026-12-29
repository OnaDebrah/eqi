import unittest
import numpy as np
from evoquant.numerical import bisect,integrate,heat
class Numerical(unittest.TestCase):
    def test_root(self): self.assertAlmostEqual(bisect(lambda x:x*x-2,0,2),np.sqrt(2),9)
    def test_bad_root(self):
        with self.assertRaises(ValueError): bisect(lambda x:x*x+1,0,2)
    def test_rk(self): self.assertAlmostEqual(float(integrate(lambda t,y:-y,1,0,1,100)),np.exp(-1),9)
    def test_heat(self):
        x,y=heat(40,1600,.1,.5); self.assertLess(max(abs(y-np.exp(-np.pi**2*.1)*np.sin(np.pi*x))),.001)
    def test_unstable(self):
        with self.assertRaises(ValueError): heat(20,1,.1,0)
