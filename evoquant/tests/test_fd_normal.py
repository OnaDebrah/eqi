import unittest
from evoquant.pricing.normal_numerics import fd_call
from evoquant.pricing.bachelier import price
class TestFD(unittest.TestCase):
    def test_refinement(self):
        p=price(100,100,20,1,.02)
        errors=[abs(fd_call(100,100,20,1,.02,cells=n)-p) for n in (80,160,320)]
        self.assertGreater(errors[0],errors[1]); self.assertGreater(errors[1],errors[2]); self.assertLess(errors[2],.01)
    def test_invalid(self):
        with self.assertRaises(ValueError): fd_call(100,100,20,1,cells=3)
