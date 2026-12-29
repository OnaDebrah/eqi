"""Error types, optional logging and the checked portfolio solvers. No network."""
import contextlib
import io
import logging
import tempfile
import unittest
from http.client import IncompleteRead
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import numpy as np

import evoquant
from evoquant import errors, matrix
from evoquant.data import FREDClient, providers
from evoquant.logs import disable_logging, enable_logging
from evoquant.pricing import rates
from evoquant.strategies import checked, risk_parity, robust


def market(seed, n=6, months=60):
    r = np.random.default_rng(seed).normal(0.006, 0.04, (months, n)) + \
        np.random.default_rng(seed + 100).normal(0, 0.03, (months, 1))
    return r, r.mean(axis=0), np.cov(r, rowvar=False)


class ErrorTests(unittest.TestCase):
    def test_every_error_is_also_the_standard_type_it_replaced(self):
        for kind, standard in ((errors.InputError, ValueError), (errors.SolverError, RuntimeError),
                               (errors.ConvergenceError, RuntimeError), (errors.NumericalError, FloatingPointError),
                               (errors.ProviderError, RuntimeError)):
            self.assertTrue(issubclass(kind, standard) and issubclass(kind, evoquant.EvoQuantError))
        self.assertIs(providers.ProviderError, errors.ProviderError)

    def test_a_solver_that_runs_out_of_steps_says_so(self):
        a = np.diag([1.0, 10.0, 1000.0])
        with self.assertRaises(errors.ConvergenceError):
            matrix.cg(a, np.ones(3), maxiter=1)


class CheckedSolverTests(unittest.TestCase):
    def test_missing_values_are_refused(self):
        r, mu, cov = market(1)
        bad_mu, bad_cov, bad_r = mu.copy(), cov.copy(), r.copy()
        bad_mu[1] = bad_cov[0, 1] = bad_cov[1, 0] = bad_r[3, 2] = np.nan
        for call in (lambda: checked.robust_weights(bad_mu, cov), lambda: checked.robust_weights(mu, bad_cov),
                     lambda: checked.erc_weights(bad_cov), lambda: checked.inverse_vol(bad_cov),
                     lambda: checked.scenario_weights(bad_r, cov), lambda: checked.robust_weights(mu, cov, kappa=np.nan)):
            with self.assertRaises(errors.InputError):
                call()

    def test_a_matrix_that_is_not_a_covariance_is_refused(self):
        for cov in ([[1, .5], [.2, 1]], [[1, 2], [2, 1]], [[0, 0], [0, 1]], [[1, 0, 0], [0, 1, 0]], [["a", 0], [0, 1]]):
            with self.assertRaises(errors.InputError):
                checked.inverse_vol(cov)

    def test_answers_match_the_recorded_solvers(self):
        for seed in range(8):
            r, mu, cov = market(seed)
            np.testing.assert_array_equal(checked.erc_weights(cov), risk_parity.erc_weights(cov))
            np.testing.assert_array_equal(checked.inverse_vol(cov), risk_parity.inverse_vol(cov))
            for penalties in ((0, 0, 0), (.02, 0, 0), (0, .01, .02)):
                np.testing.assert_array_equal(checked.robust_weights(mu, cov, *penalties),
                                              robust.robust_weights(mu, cov, *penalties))

    def test_stopping_early_is_an_error(self):
        r, mu, cov = market(2)
        cov = cov * np.outer(np.arange(1, 7), np.arange(1, 7))
        with self.assertRaises(errors.ConvergenceError):
            checked.erc_weights(cov, max_iter=1)
        with mock.patch.object(robust, "robust_weights", lambda *a: np.full(6, 1 / 6)):
            with self.assertRaises(errors.ConvergenceError):
                checked.robust_weights(mu, cov)

    def test_the_gap_bounds_the_shortfall_from_the_best_portfolio(self):
        for seed in range(5):
            r, mu, cov = market(seed)
            w = checked.scenario_weights(r[:12], cov)
            value = lambda x: (r[:12] @ x).min() - x @ cov @ x
            for x in np.random.default_rng(seed).dirichlet(np.ones(6) * .5, 2000):
                self.assertLessEqual(value(x), value(w) + 1e-6)
            self.assertGreaterEqual(value(w), value(robust.scenario_weights(r[:12], cov)))


class LoggingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(disable_logging)

    def test_silent_until_enabled_then_written_to_the_file(self):
        _, _, cov = market(3)
        screen = io.StringIO()
        with contextlib.redirect_stderr(screen):
            checked.erc_weights(cov)
            logging.getLogger("evoquant.test").warning("not shown")
        self.assertEqual(screen.getvalue(), "")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.log"
            enable_logging("DEBUG", path)
            enable_logging("DEBUG", path)      # a repeated call must not write lines twice
            checked.erc_weights(cov)
            disable_logging()
            self.assertEqual(path.read_text().count("erc_weights: 6 assets"), 1)

    def test_a_bad_level_or_file_changes_nothing(self):
        logger = logging.getLogger("evoquant"); before = (logger.level, list(logger.handlers))
        with self.assertRaises(ValueError):
            enable_logging("LOUD")
        with self.assertRaises(OSError):
            enable_logging("INFO", "/no/such/folder/run.log")
        self.assertEqual((logger.level, list(logger.handlers)), before)

    def test_a_failed_download_is_logged_without_the_key(self):
        client = FREDClient("SECRET-KEY")
        for failure in (HTTPError("https://x/?api_key=SECRET-KEY", 400, "SECRET-KEY", {}, None), IncompleteRead(b""), TimeoutError()):
            with mock.patch.object(providers, "urlopen", side_effect=failure), self.assertLogs("evoquant", "DEBUG") as seen:
                with self.assertRaises(errors.ProviderError) as raised:
                    client.series_observations("GDP", "2020-01-01", "2020-02-01")
            text = "\n".join(seen.output) + str(raised.exception)
            self.assertIn("fred/series/observations", text)
            self.assertNotIn("SECRET-KEY", text)

    def test_an_unfinished_rate_fit_warns(self):
        x = .03 + np.cumsum(np.random.default_rng(0).normal(0, .001, 200))
        with self.assertLogs("evoquant.pricing.rates", "WARNING"):
            fit = rates.cir_quasi_mle(x, 1 / 252, max_iter=1)
        self.assertFalse(fit["success"])


if __name__ == "__main__":
    unittest.main()
