import unittest
import numpy as np
from evoquant.strategies.value import dcf,sector_score,margin
class ValueTest(unittest.TestCase):
    def test_perpetuity(self): self.assertAlmostEqual(dcf([5,5],.1,0),50)
    def test_invalid(self):
        with self.assertRaises(ValueError): dcf([5],.03,.03)
    def test_rank(self):
        np.testing.assert_allclose(sector_score([[1],[2],[100],[200]],[0,0,1,1]),[.25,.75,.25,.75])
    def test_missing(self): self.assertTrue(np.isnan(sector_score([[np.nan],[2]],[0,0])[0]))
    def test_margin(self): self.assertAlmostEqual(margin(75,100),.25)
