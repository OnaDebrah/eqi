import unittest
import numpy as np
from evoquant.strategies.pairs import fit_pair,ou_fit,signal,kalman,backtest
class PairsTest(unittest.TestCase):
    def test_ols(self):
        x=np.arange(20.); a,b,e=fit_pair(2+3*x,x); self.assertAlmostEqual(a,2); self.assertAlmostEqual(b,3)
    def test_signal(self):
        self.assertEqual(signal(2.5,0),-1); self.assertEqual(signal(-2.5,0),1); self.assertEqual(signal(.2,-1),0); self.assertEqual(signal(4,-1),0)
    def test_ou(self):
        s=np.array([.5**i for i in range(20)]); self.assertAlmostEqual(ou_fit(s)['half_life'],1)
    def test_kalman_causal(self):
        x=np.arange(20.); y=2+x; np.testing.assert_allclose(kalman(y,x)[:10],kalman(y[:10],x[:10]))
    def test_flat(self):
        p=np.ones((10,2))*100; r=backtest(p,np.zeros(10),np.ones(10)); np.testing.assert_allclose(r['equity'],1)
    def test_delay_and_cost(self):
        p=np.ones((6,2))*100; z=np.array([0,2.5,2.5,0,0,0]); r=backtest(p,z,np.ones(6),borrow=0); self.assertEqual(r['equity'][1],1); self.assertLess(r['equity'][2],1); self.assertLess(r['equity'][3],1); self.assertEqual(r['positions'][-1],0)
    def test_invalid(self):
        with self.assertRaises(ValueError): fit_pair(np.ones(20),np.ones(20))
