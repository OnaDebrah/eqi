import unittest
import numpy as np
from evoquant.strategies.carry_event import *
class CarryEventTests(unittest.TestCase):
    def test_fx_identity(self):
        self.assertAlmostEqual(fx_excess(1.1,1.1,.02,.06),.04)
        f=covered_forward(1.1,.02,.06)
        self.assertAlmostEqual(fx_excess(1.1,f,.02,.06),0.,places=14)
        self.assertLess(fx_excess(1.1,1.,.02,.06),0)
    def test_units_and_domains(self):
        with self.assertRaises(ValueError): covered_forward(0,.02,.06)
        with self.assertRaises(ValueError): fx_excess(1,1,.02,-2)
        with self.assertRaises(ValueError): zero_price(100,.04,-1)
    def test_bond_exact_roll(self):
        p=zero_price(100,.04,5);q=zero_price(100,.035,4)
        self.assertAlmostEqual(np.log(q/p),.04+4*(.04-.035))
        self.assertAlmostEqual(zero_price(100,.1,0),100)
    def test_scale_is_causal(self):
        x=np.linspace(-.01,.01,100);y=x.copy();y[80:]=.5
        np.testing.assert_array_equal(lagged_scale(x)[:81],lagged_scale(y)[:81])
        self.assertTrue(np.all(lagged_scale(x)<=2))
    def test_accounting_costs(self):
        net,turn=reset_swap_returns([.01,.02,-.01],[1,1,-1],10)
        np.testing.assert_allclose(turn,[1,0,3])
        np.testing.assert_allclose(net,[.009,.02,.007])
        self.assertEqual(sum(turn),4)
    def test_complete_event_window(self):
        np.testing.assert_array_equal(event_windows(np.arange(6.),[2,4]),[[1,2,3],[3,4,5]])
        with self.assertRaises(ValueError): event_windows(np.arange(6.),[0])
        with self.assertRaises(ValueError): event_windows(np.arange(6.),[2.5])
    def test_drawdown_initial_capital(self):
        self.assertAlmostEqual(metrics([-.1,0])['mdd'],.1)
        with self.assertRaises(ValueError): metrics([0,-1])
if __name__=='__main__': unittest.main()
