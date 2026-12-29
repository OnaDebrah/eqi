import unittest
import numpy as np
from evoquant.numerical_advanced import adaptive_rk4,diffusion
class AdvancedNumericalTests(unittest.TestCase):
    def test_adaptive(self):
        y,a,r=adaptive_rk4(lambda t,y:-y,1.,0.,1.,1e-10,1e-9)
        self.assertAlmostEqual(float(y),np.exp(-1),places=8)
        self.assertGreater(a,0)
    def test_manufactured(self):
        x,y=diffusion(lambda x:x,20,10,.1,left=lambda t:t,right=lambda t:1+t,source=lambda x,t:1.)
        np.testing.assert_allclose(y,x+.1,atol=1e-12)
    def test_modes(self):
        x,y=diffusion(lambda x:np.sin(np.pi*x)+.3*np.sin(3*np.pi*x),40,400,.1)
        np.testing.assert_allclose(y,np.exp(-np.pi**2*.1)*np.sin(np.pi*x)+.3*np.exp(-9*np.pi**2*.1)*np.sin(3*np.pi*x),atol=.0003)
    def test_unstable(self):
        with self.assertRaises(ValueError): diffusion(lambda x:x,20,1,1.,0.)
