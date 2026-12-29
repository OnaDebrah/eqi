import unittest, math, random
from evoquant.pricing.bachelier import price
from evoquant.stochastic.brownian_motion import path
class BachelierTests(unittest.TestCase):
    def test_atm(self): self.assertAlmostEqual(price(100,100,20,1),20/math.sqrt(2*math.pi))
    def test_parity(self): self.assertAlmostEqual(price(105,100,20,2,.03)-price(105,100,20,2,.03,True),5*math.exp(-.06))
    def test_zero(self): self.assertEqual(price(-5,-10,0,1),5)
    def test_path(self): self.assertEqual(path(1,2,0,2,2,random.Random(1)),[1,3,5])
    def test_invalid(self):
        with self.assertRaises(ValueError): price(1,1,-1,1)
