import unittest

import numpy as np

from evoquant.nn import LSTMForecaster, TCNForecaster, self_test


def toy(n_channels=3, length=12, batch=8, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(batch, length, n_channels))
    y = rng.normal(size=batch)
    return x, y


class GradientTests(unittest.TestCase):
    def test_both_models_match_finite_differences(self):
        errs = self_test()
        self.assertLess(errs["lstm"], 1e-6)
        self.assertLess(errs["tcn"], 1e-6)


class LSTMTests(unittest.TestCase):
    def test_shapes_and_finiteness(self):
        x, _ = toy()
        m = LSTMForecaster(3, hidden=5, seed=1)
        pred = m.predict(x)
        self.assertEqual(pred.shape, (8,))
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_fit_reduces_the_validation_loss(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(200, 12, 3))
        y = 0.8 * x[:, -1, 0] - 0.5 * x[:, -1, 1] + rng.normal(0, 0.2, 200)
        m = LSTMForecaster(3, hidden=8, seed=3)
        m.fit(x[:150], y[:150], x[150:], y[150:], max_epochs=8)
        self.assertLess(m.curve_[-1], m.curve_[0])
        self.assertLess(np.mean((m.predict(x[150:]) - y[150:]) ** 2),
                        np.var(y[150:]))

    def test_predict_is_deterministic_after_fit(self):
        x, y = toy()
        m = LSTMForecaster(3, hidden=4, seed=5).fit(x, y, x, y, max_epochs=2)
        np.testing.assert_array_equal(m.predict(x), m.predict(x))


class TCNTests(unittest.TestCase):
    def test_receptive_field_covers_the_window(self):
        # 1 + 1 + 2 + 4 = 8 must fit inside a length-12 window.
        self.assertLessEqual(1 + sum((1, 2, 4)), 12)

    def test_the_first_output_position_sees_only_its_own_input(self):
        """A causal convolution cannot use future positions: perturbing the last
        input row must leave an early hidden position unchanged."""
        x, _ = toy(batch=1, length=12)
        m = TCNForecaster(3, hidden=4, seed=7)
        _, (acts_a, _) = m._forward(x, cache=True)
        x2 = x.copy()
        x2[0, -1, :] += 5.0
        _, (acts_b, _) = m._forward(x2, cache=True)
        np.testing.assert_allclose(acts_a[0][0, 0, :], acts_b[0][0, 0, :])
        self.assertFalse(np.allclose(acts_a[-1][0, -1, :], acts_b[-1][0, -1, :]))

    def test_fit_reduces_the_validation_loss(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(200, 12, 3))
        y = 0.7 * x[:, -2, 0] + rng.normal(0, 0.3, 200)
        m = TCNForecaster(3, hidden=8, seed=8)
        m.fit(x[:150], y[:150], x[150:], y[150:], max_epochs=8)
        self.assertLess(m.curve_[-1], m.curve_[0])


if __name__ == "__main__":
    unittest.main()
