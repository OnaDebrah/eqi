import unittest
import numpy as np
from evoquant.strategies.microstructure import (OrderBook, amihud,
                                                effective_spread, kyle_lambda,
                                                queue_fill_probability,
                                                roll_spread, simulate_snapshots)


class MicroTests(unittest.TestCase):
    def test_book_basics(self):
        ob = OrderBook()
        ob.add("bid", 99, 100)
        ob.add("bid", 98, 200)
        ob.add("ask", 101, 150)
        ob.add("ask", 102, 250)
        self.assertEqual(ob.best_bid(), 99)
        self.assertEqual(ob.best_ask(), 101)
        self.assertAlmostEqual(ob.mid(), 100.0)
        self.assertAlmostEqual(ob.spread(), 2.0)
        self.assertAlmostEqual(ob.obi(levels=2), (300 - 400) / 700)
        self.assertAlmostEqual(ob.obi(levels=1), (100 - 150) / 250)

    def test_market_order_walks_book(self):
        ob = OrderBook()
        ob.add("ask", 101, 50)
        ob.add("ask", 102, 100)
        fills = ob.market("buy", 120)
        self.assertEqual(fills, [(101, 50), (102, 70)])
        self.assertEqual(ob.best_ask(), 102)

    def test_cancel(self):
        ob = OrderBook()
        oid = ob.add("bid", 99, 100)
        ob.cancel(oid)
        self.assertIsNone(ob.best_bid())

    def test_insufficient_depth(self):
        ob = OrderBook()
        ob.add("ask", 101, 10)
        with self.assertRaises(ValueError):
            ob.market("buy", 20)

    def test_snapshot_identities(self):
        snap = simulate_snapshots(2000, seed=1)
        self.assertTrue(np.all(snap["obi"] >= -1) and np.all(snap["obi"] <= 1))
        self.assertTrue(np.all(snap["bid_depth"] > 0))
        self.assertTrue(np.all(snap["spread"] > 0))

    def test_roll_spread(self):
        rng = np.random.default_rng(2)
        mid = np.cumsum(rng.normal(0, 0.01, 5000)) + 100
        s = roll_spread(mid)
        self.assertGreaterEqual(s, 0)

    def test_kyle_lambda(self):
        rng = np.random.default_rng(3)
        x = rng.normal(0, 100, 2000)
        y = 0.001 * x + rng.normal(0, 0.001, 2000)
        lam = kyle_lambda(y, x)
        self.assertAlmostEqual(lam, 0.001, delta=0.0002)

    def test_amihud(self):
        r = np.array([0.01, -0.02, 0.005])
        v = np.array([100, 200, 400])
        val = amihud(r, v)
        self.assertGreater(val, 0)

    def test_effective_spread(self):
        self.assertAlmostEqual(effective_spread(100.05, 100.0, "buy"), 0.1, places=12)
        self.assertAlmostEqual(effective_spread(99.95, 100.0, "sell"), 0.1, places=12)

    def test_queue_fill(self):
        p_front = queue_fill_probability(0, seed=4)
        p_back = queue_fill_probability(10_000, seed=4)
        self.assertGreater(p_front, p_back)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            kyle_lambda(np.zeros(5), np.zeros(5))
        with self.assertRaises(ValueError):
            queue_fill_probability(-1)


if __name__ == "__main__":
    unittest.main()
