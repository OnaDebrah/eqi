import unittest
import numpy as np
from evoquant.kelly import binary_stake, scenario_stakes


class KellyTests(unittest.TestCase):
    def test_binary(self):
        self.assertAlmostEqual(binary_stake(.4, 2), .1)
        self.assertEqual(binary_stake(.2, 1), 0)
        self.assertEqual(binary_stake(1, 2), .95)
        with self.assertRaises(ValueError):
            binary_stake(.4, 0)
        weights, gap, _ = scenario_stakes([[2], [-1]], [.4, .6])
        np.testing.assert_allclose(weights, [.1])
        self.assertLessEqual(gap, 1e-8)

    def test_independent_tickets(self):
        for cap, expected in [(.95, 5/26), (.3, .15)]:
            weights, gap, _ = scenario_stakes(
                [[1, 1], [1, -1], [-1, 1], [-1, -1]],
                [.36, .24, .24, .16], cap)
            np.testing.assert_allclose(weights, [expected, expected], atol=1e-8)
            self.assertLessEqual(gap, 1e-8)

    def test_unfinished_solve(self):
        _, gap, steps = scenario_stakes([[2], [-1]], [.4, .6], budget=0)
        self.assertGreater(gap, .1)
        self.assertEqual(steps, 0)
