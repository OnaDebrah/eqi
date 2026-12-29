import unittest
import numpy as np
from evoquant.econometrics import (
    autoregressive_forecast, filter_step, johansen_trace_pair, yule_walker,
)


class EconometricsTests(unittest.TestCase):
    def test_covariance_and_conditional_regression(self):
        x = np.array([-1., 0., 2., -1.])
        np.testing.assert_allclose(yule_walker(x, 1), [-1/3])
        np.testing.assert_allclose(autoregressive_forecast(x[:, None]), [1.])

    def test_filter_fixture(self):
        mean, var = filter_step(1, .25, 3, phi=.8, intercept=.2, q=.09, r=.75)
        self.assertAlmostEqual(mean, 1.5)
        self.assertAlmostEqual(var, .1875)
        with self.assertRaises(ValueError):
            filter_step(1, .25, 3, phi=.8, intercept=.2, q=.09, r=0)

    def test_rank_invariance(self):
        pair = np.random.default_rng(99).normal(size=(100, 2)).cumsum(axis=0)
        trace = johansen_trace_pair(pair)
        np.testing.assert_allclose(trace, johansen_trace_pair(pair @ [[1, 3], [2, 1]]))
        self.assertGreater(trace[0], trace[1])
        with self.assertRaises(ValueError):
            johansen_trace_pair(np.ones((100, 2)))
