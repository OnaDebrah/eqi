import unittest
import numpy as np
from evoquant.capm import market_fit, rolling_betas


class CAPMTests(unittest.TestCase):
    def test_exact_line(self):
        x=np.array([-2.,0.,1.,3.])
        y=np.column_stack((1+2*x,-1-.5*x))
        a,b=market_fit(x,y)
        np.testing.assert_allclose(a,[1,-1],atol=1e-14)
        np.testing.assert_allclose(b,[2,-.5],atol=1e-14)

    def test_rolling(self):
        x=np.arange(8,dtype=float)
        self.assertTrue(np.allclose(rolling_betas(x,2*x+1,4),2))

    def test_constant_rejected(self):
        with self.assertRaises(ValueError):
            market_fit([1,1,1],[0,1,2])
