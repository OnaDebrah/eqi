import unittest
import numpy as np
from evoquant.risk.tail import (christoffersen_independence, component_es,
                                cornish_fisher_var, evt_var_es,
                                historical_es, historical_var, kupiec_pof,
                                normal_es, normal_var, pot_fit, t_es, t_var)


class TailTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.losses = rng.standard_t(4, 2000) * 0.01

    def test_historical_var_es_order(self):
        v = historical_var(self.losses, 0.99)
        e = historical_es(self.losses, 0.99)
        self.assertGreaterEqual(e, v)

    def test_normal_es_closed_form(self):
        v = normal_var(0, 1, 0.99)
        e = normal_es(0, 1, 0.99)
        self.assertAlmostEqual(e, np.exp(-0.5 * v * v) / (np.sqrt(2 * np.pi) * 0.01), places=10)
        self.assertGreater(e, v)

    def test_t_es(self):
        v = t_var(0, 1, 5, 0.99)
        e = t_es(0, 1, 5, 0.99)
        self.assertGreater(e, v)
        self.assertGreater(t_var(0, 1, 4, 0.99), normal_var(0, 1, 0.99))

    def test_evt_returns_and_tail_index(self):
        v, e = evt_var_es(self.losses, 0.99, 0.90)
        self.assertGreater(e, v)
        self.assertGreater(v, 0)
        fit = pot_fit(self.losses, 0.90)
        self.assertGreaterEqual(fit["n_exceed"], 10)

    def test_kupiec(self):
        n = 1000
        hits = np.zeros(n, dtype=int)
        hits[:5] = 1
        lr, p = kupiec_pof(hits, n, 0.99)
        self.assertGreater(lr, 0)
        self.assertTrue(0 <= p <= 1)
        # Too many exceedances should reject.
        hits_many = np.zeros(n, dtype=int)
        hits_many[:50] = 1
        _, p_many = kupiec_pof(hits_many, n, 0.99)
        self.assertLess(p_many, 0.05)

    def test_christoffersen(self):
        hits = np.zeros(500, dtype=int)
        hits[::10] = 1
        _, p = christoffersen_independence(hits, 0.99)
        self.assertTrue(0 <= p <= 1)

    def test_christoffersen_known_value(self):
        # Runs of hits: n00=78, n01=4, n10=4, n11=16 over 102 transitions.
        block = [0] * 16 + [1] * 5
        hits = np.array(block * 4 + [0] * 19)
        n00, n01, n10, n11 = 78, 4, 4, 16
        self.assertEqual(hits.size - 1, n00 + n01 + n10 + n11)
        pi = (n01 + n11) / (n00 + n01 + n10 + n11)
        p01, p11 = n01 / (n00 + n01), n11 / (n10 + n11)
        null = (1 - pi) ** (n00 + n10) * pi ** (n01 + n11)
        alt = ((1 - p01) ** n00 * p01 ** n01
               * (1 - p11) ** n10 * p11 ** n11)
        lr, p = christoffersen_independence(hits, 0.99)
        self.assertAlmostEqual(lr, -2 * np.log(null / alt), places=8)
        self.assertLess(p, 1e-6)

    def test_christoffersen_size_under_independence(self):
        # Independent hits: a 5 percent test should reject about 5 percent.
        rng = np.random.default_rng(7)
        p = [christoffersen_independence(rng.random(2000) < 0.05, 0.95)[1]
             for _ in range(400)]
        rate = np.mean(np.array(p) < 0.05)
        self.assertTrue(0.02 < rate < 0.09, rate)

    def test_component_es_sums(self):
        rng = np.random.default_rng(2)
        r = rng.normal(0, 0.01, (500, 4))
        w = np.array([0.4, 0.3, 0.2, 0.1])
        comp, total = component_es(w, r, 0.95)
        self.assertAlmostEqual(float(comp.sum()), total, places=12)

    def test_cornish_fisher(self):
        v = cornish_fisher_var(0, 1, -0.5, 1.0, 0.99)
        self.assertGreater(v, 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            historical_var(np.zeros(5), 0.99)
        with self.assertRaises(ValueError):
            kupiec_pof(np.zeros(10), 10, 1.5)


if __name__ == "__main__":
    unittest.main()
