import unittest
from datetime import datetime, timezone
from evoquant import portfolio_variance, abm_moments, asof_value
class CoreTests(unittest.TestCase):
    def test_variance(self):
        self.assertAlmostEqual(portfolio_variance([.5,.5], [[.04,.01],[.01,.09]]), .0375)
    def test_abm(self):
        self.assertEqual(abm_moments(100,2,3,4),(108,36))
        with self.assertRaises(ValueError): abm_moments(100,2,-3,4)
    def test_asof(self):
        t=lambda d: datetime(2020,1,d,tzinfo=timezone.utc)
        rows=[(t(1),t(2),10),(t(1),t(4),99),(t(3),t(5),20)]
        self.assertIsNone(asof_value(rows,t(1)))
        self.assertEqual(asof_value(rows,t(3)),10)
        self.assertEqual(asof_value(rows,t(4)),99)
        self.assertEqual(asof_value(rows,t(5)),20)
    def test_shape(self):
        with self.assertRaises(ValueError): portfolio_variance([1,2],[[1]])
