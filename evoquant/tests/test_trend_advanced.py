import unittest
import numpy as np
from evoquant.strategies.trend import breakout
from evoquant.strategies.trend_advanced import breakout_stream,rsi,macd,reality_check
class AdvancedTrend(unittest.TestCase):
    def test_deque(self):
        p=np.random.default_rng(42).integers(1,20,300)
        for n in (1,3,55,301): np.testing.assert_array_equal(breakout(p,n),breakout_stream(p,n))
    def test_rsi(self):
        self.assertEqual(rsi([1,2,3],2)[-1],100)
        self.assertEqual(rsi([3,2,1],2)[-1],0)
        self.assertEqual(rsi([1,1,1],2)[-1],50)
    def test_macd(self):
        for x in macd([2]*40): np.testing.assert_allclose(x,0,atol=1e-14)
    def test_bootstrap(self):
        self.assertEqual(reality_check(np.zeros((20,2)),reps=19),1)
        self.assertEqual(reality_check(np.ones((20,2)),reps=19),.05)
