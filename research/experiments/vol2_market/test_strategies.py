"""Checks on made-up returns. No market data."""
import unittest
import numpy as np
import strategies as S

ALL = np.array([y * 100 + m for y in range(1963, 2027) for m in range(1, 13)]); ALL = ALL[ALL <= 202610]
FAST = [n for n in S.START if n != "C33-MKT-02"]


def world(premium, seed=1, first=198701):
    """Persistent industry drifts, low-risk industries with the same mean, and calm/stress markets."""
    M = ALL[ALL >= first]; g = np.random.default_rng(seed); n = M.size; drift = np.zeros((49, n)); state = np.zeros(n, int)
    for t in range(1, n):
        drift[:, t] = .95 * drift[:, t - 1] + g.normal(0, .004 * premium, 49)
        state[t] = state[t - 1] if g.random() < (.97 if state[t - 1] == 0 else .92) else 1 - state[t - 1]
    mkt = g.normal(np.where(state == 0, .006 + .006 * premium, .006 - .03 * premium), np.where(state == 0, .03, .03 + .05 * premium))
    rf = np.full(n, .003); vol = np.linspace(.02, .02 + .05 * premium, 49)[:, None]
    ind = .5 * mkt + rf + .003 + drift + vol * g.normal(size=(49, n))
    return {"industry": (M, {f"I{i}": ind[i] for i in range(49)}), "factors": (M, {"Mkt-RF": mkt, "RF": rf})}


class Checks(unittest.TestCase):
    def test_future_does_not_change_past(self):
        a = S.inputs(world(1, first=200601)); b = {k: v.copy() for k, v in a.items()}; cut = 200
        for k in ("R", "mkt", "bill", "mbill"):
            b[k][..., cut:] = b[k][..., cut:] * -.5 + .01
        for name in S.START:
            for u, v in zip(S.build(name, a)[3:], S.build(name, b)[3:]):
                if u is not None:
                    np.testing.assert_allclose(u[:, :cut], v[:, :cut], atol=1e-9, err_msg=name)
                    self.assertTrue(np.isfinite(u[:, cut - 1]).all(), name)

    def test_accounting_matches_a_share_ledger(self):
        g = np.random.default_rng(2); R = g.normal(.01, .05, (3, 9)); bill = g.uniform(0, .004, 9)
        W = np.full((3, 9), np.nan); W[:, 2:] = g.normal(.2, .3, (3, 7))
        x, tr = S.account(W, R, bill); hold, cash = np.zeros(3), 1.0
        self.assertTrue(np.isnan(x[:3]).all())
        for t in range(2, 8):
            wealth = hold.sum() + cash; want = W[:, t] * wealth
            self.assertAlmostEqual(tr[t + 1], np.abs(want - hold).sum() / wealth)
            cash -= (want - hold).sum(); hold = want * (1 + R[:, t + 1]); cash *= 1 + bill[t + 1]
            self.assertAlmostEqual(x[t + 1], (hold.sum() + cash) / wealth - 1 - bill[t + 1])

    def test_planted_effects_are_found(self):
        r = S.evaluate(world(1.5), FAST)
        for k in ("C31-MKT-02", "C35-MKT-02", "C50-MKT-02", "C51-MKT-02", "C54-MKT-02"):
            self.assertGreater(r[k]["main"]["primary"], 0, k)
        for k in ("C50-MKT-02", "C51-MKT-02", "C54-MKT-02"):
            self.assertEqual(r[k]["verdict"], "Supported", k)

    def test_no_effect_is_rarely_supported(self):
        names = ["C31-MKT-02", "C35-MKT-02", "C48-MKT-02", "C50-MKT-02"]
        hits = sum(v["verdict"] == "Supported" for s in range(6) for v in S.evaluate(world(0, s, 198701), names).values())
        self.assertLessEqual(hits, 1)

    def test_windows_and_costs(self):
        r = S.evaluate(world(1), ["C36-MKT-02", "C50-MKT-02"])
        for k, v in r.items():
            self.assertEqual((v["main"]["from"], v["main"]["to"]), (S.START[k], 202610)); self.assertLess(v["before"]["to"], S.START[k])
        x = r["C50-MKT-02"]["main"]; self.assertAlmostEqual(x["net0"]["mean"] - x["net10"]["mean"], .001 * x["traded_per_year"])
        self.assertLess(r["C36-MKT-02"]["main"]["traded_per_year"], r["C36-MKT-02"]["main"]["benchmark_traded_per_year"])

    def test_parts(self):
        np.testing.assert_allclose(S.ranks(np.array([[3.], [1.], [1.], [2.]]))[:, 0], [.5, -1/3, -1/3, 1/6])
        g = np.random.default_rng(3); X = g.uniform(-.5, .5, (49 * 200, 5)); y = .02 * X[:, 1] + g.normal(0, .02, len(X))
        for learner in (S.ridge, S.boosting):
            p = learner(X, y)(X[:49]); self.assertGreater(np.corrcoef(p, X[:49, 1])[0, 1], .8)
        R = g.normal(.01, .05, (49, 40)); X, y = S.panel(R)
        self.assertAlmostEqual(y[4, 36], R[4, 37] - R[:, 37].mean())
        self.assertEqual(int(np.argmax(X[:, 38, 0])), int(np.argmax(R[:, 38])))
        T = np.array([[.5] * 3, [-.5] * 3]); W = S.banded(T, np.zeros((2, 3)), np.zeros(3))
        np.testing.assert_allclose(W[:, 2], [.5 - .001 / .018, -.5 + .001 / .018])
        full = S.momentum(R); W = S.banded(full, R, np.zeros(40)); k = np.isfinite(W).all(0)
        np.testing.assert_allclose(W[:, k].sum(0), 0, atol=1e-9)
        self.assertLess(np.abs(W[:, k] - full[:, k]).max(), 2.5 * .001 / .018)


if __name__ == "__main__":
    unittest.main()
