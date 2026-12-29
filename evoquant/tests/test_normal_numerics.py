import unittest
from evoquant.pricing.normal_numerics import implied_vol, bridge_crossing
from evoquant.pricing.bachelier import price
class TestNumerics(unittest.TestCase):
    def test_roundtrip(self):
        for f in [-10,0,10]:
            for put in [False,True]:
                self.assertAlmostEqual(implied_vol(f,0,price(f,0,12,1,.03,put),1,.03,put),12,places=8)
    def test_floor(self):
        self.assertEqual(implied_vol(10,0,10,1),0)
        with self.assertRaises(ValueError): implied_vol(10,0,9,1)
    def test_bridge(self):
        import math
        self.assertAlmostEqual(bridge_crossing(0,0,1,1,1),math.exp(-2))
        self.assertEqual(bridge_crossing(0,1,1,1,1),1)
