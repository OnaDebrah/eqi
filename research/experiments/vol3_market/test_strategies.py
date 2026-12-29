"""Checks on made-up returns. No market data."""
import unittest
import numpy as np
import strategies as S
from evoquant.nn.baseline import self_test

ALL = np.array([y * 100 + m for y in range(1963, 2027) for m in range(1, 13)]); ALL = ALL[ALL <= 202610]


def world(premium, seed=1, first=198701):
    """Persistent industry drifts and a trending market."""
    M = ALL[ALL >= first]; g = np.random.default_rng(seed); n = M.size; drift = np.zeros((49, n)); trend = np.zeros(n)
    for t in range(1, n):
        drift[:, t] = .95 * drift[:, t - 1] + g.normal(0, .004 * premium, 49); trend[t] = .97 * trend[t - 1] + g.normal(0, .006 * premium)
    mkt = trend + .004 + g.normal(0, .035, n); rf = np.full(n, .003); ind = .5 * mkt + rf + .003 + drift + .045 * g.normal(size=(49, n))
    return {"industry": (M, {f"I{i}": ind[i] for i in range(49)}), "factors": (M, {"Mkt-RF": mkt, "RF": rf})}


def light():
    S.SEEDS, S.EPOCHS, S.PATIENCE = 1, 6, 3


def numeric(loss, p):
    out = []
    for a in p:
        g = np.zeros_like(a)
        for i in np.ndindex(a.shape):
            old = a[i]; a[i] = old + 1e-6; up = loss(); a[i] = old - 1e-6; down = loss(); a[i] = old; g[i] = (up - down) / 2e-6
        out.append(g)
    return out


class Checks(unittest.TestCase):
    def setUp(self):
        self.kept = S.SEEDS, S.EPOCHS, S.PATIENCE, S.formulas; light()

    def tearDown(self):
        S.SEEDS, S.EPOCHS, S.PATIENCE, S.formulas = self.kept

    def test_future_does_not_change_past(self):
        draw = S.formulas; S.formulas = lambda count: draw(20)
        a = S.V2.inputs(world(1, first=200301)); b = {k: v.copy() for k, v in a.items()}; cut = 225
        for k in ("R", "mkt", "bill", "mbill"): b[k][..., cut:] = b[k][..., cut:] * -.5 + .01
        for name in S.START:
            for u, v in zip(S.build(name, a)[3:], S.build(name, b)[3:]):
                if u is not None:
                    np.testing.assert_allclose(u[:, :cut], v[:, :cut], atol=1e-9, err_msg=name)
                    self.assertTrue(np.isfinite(u[:, cut - 1]).all(), name)

    def test_gradients(self):
        g = np.random.default_rng(3); x, y = g.normal(size=(6, 5)), g.normal(size=6); q = g.normal(size=(6, 7, 2))
        for init, f, grad, data in ((S.mlp_init, S.mlp_forward, S.mlp_gradients, x), (S.attention_init, S.attention_forward, S.attention_gradients, q)):
            p = init(4, data.shape[-1])
            for a, b in zip(grad(data, y, p, 0.0), numeric(lambda: float(np.mean((f(data, p) - y) ** 2)), p)): np.testing.assert_allclose(a, b, atol=1e-6)
        X, r = g.normal(size=(6, 9, 5)), g.normal(.01, .05, (6, 9)); p = [g.normal(size=(5, 8)), g.normal(size=8), g.normal(size=8)]
        for a, b in zip(S.policy_loss(X, r, p, True, 0.0), numeric(lambda: S.policy_loss(X, r, p), p)): np.testing.assert_allclose(a, b, atol=1e-7)
        self.assertLess(max(self_test().values()), 1e-4)

    def test_learners_find_a_planted_signal(self):
        S.EPOCHS = 25; g = np.random.default_rng(5); X = g.uniform(-.5, .5, (49 * 200, 5)); Q = g.normal(size=(49 * 200, 12, 1)); e = g.normal(0, .02, len(X))
        for name, A, s in (("mlp", X, .03 * X[:, 1]), ("lstm", Q, .01 * Q[:, -1, 0]), ("attention", Q, .01 * Q[:, -1, 0])):
            p = S.LEARNERS[name](A, s + e)(A[:2000]); self.assertGreater(np.corrcoef(p, s[:2000])[0, 1], .7, name)

    def test_parts(self):
        g = np.random.default_rng(6); state = g.integers(0, 3, 400); q = S.q_table(state, np.where(state == 2, .02, np.where(state == 1, 0, -.02)) + g.normal(0, .01, 400))
        self.assertTrue((q[4:, 1] > q[4:, 0]).all() and (q[:2, 0] > q[:2, 1]).all())
        R = g.normal(.01, .05, (49, 130)); R[1] = R[0]; X = g.normal(size=(49, 130, 2)); A = S.neighbours(R, X); self.assertTrue(np.isnan(A[:, 58]).all())
        x = R[:, 60:120] - R[:, 60:120].mean(0); c = np.corrcoef(x) - 9 * np.eye(49); top = [set(np.argsort(-r)[:5]) for r in c]
        peers = [j for j in range(49) if j in top[7] or 7 in top[j]]; np.testing.assert_allclose(A[7, 119], X[peers, 119].mean(0))
        Z = S.sequences(R); self.assertAlmostEqual(Z[4, 50, -1, 0], (R[4, 50] - R[:, 50].mean()) / R[:, 50].std()); self.assertAlmostEqual(Z[4, 50, 0, 0], Z[4, 39, -1, 0])
        self.assertEqual(len(S.formulas(50)), 50); self.assertEqual(S.formulas(50), S.formulas(50))
        P = g.normal(.005, .03, (200, 4)); P[:, 2] += .03; a = S.allocate(P, 70)
        for k, w in a.items():
            w = w[70:]; np.testing.assert_allclose(w.sum(1), 1); self.assertTrue((w >= -1e-12).all() and w.max() <= .6 + 1e-9, k); self.assertLessEqual(np.abs(np.diff(w, axis=0)).sum(1).max(), .5 + 1e-9)
        self.assertGreater(a["ewma_adaptive"][100:, 2].mean(), .45); self.assertGreater(a["selector"][100:, 2].mean(), .4)

    def test_planted_effects_and_windows(self):
        draw = S.formulas; S.formulas = lambda count: draw(20)
        names = ["C55-MKT-02", "C59-MKT-02", "C60-MKT-02", "C63-MKT-02", "C69-MKT-02"]; r = S.evaluate(world(1.5), names, 1)
        for k, v in r.items():
            self.assertGreater(v["main"]["net10"]["mean"], 0, k); self.assertEqual((v["main"]["from"], v["main"]["to"]), (S.START[k], 202610)); self.assertLess(v["before"]["to"], S.START[k])
        for k in ("C55-MKT-02", "C60-MKT-02", "C63-MKT-02"): self.assertEqual(r[k]["verdict"], "Supported", k)
        x = r["C55-MKT-02"]["main"]; self.assertAlmostEqual(x["net0"]["mean"] - x["net10"]["mean"], .001 * x["traded_per_year"])

    def test_no_effect_is_rarely_supported(self):
        draw = S.formulas; S.formulas = lambda count: draw(15); names = ["C58-MKT-02", "C59-MKT-02", "C63-MKT-02", "C69-MKT-02", "C72-MKT-02"]
        self.assertLessEqual(sum(v["verdict"] == "Supported" for s in range(4) for v in S.evaluate(world(0, s), names, 1).values()), 1)

    def test_parallel_matches_serial(self):
        z = world(1, first=200601); S.START = {**S.START}; a = S.V2.inputs(z); X, y = S.V2.panel(a["R"]); jobs = S.segments(X, y, a["d"], "ridge")
        np.testing.assert_allclose(S.join(y.shape, S.FIRST, [S.segment(j) for j in jobs]), S.V2.forecasts(a["R"], a["d"], S.V2.ridge))


if __name__ == "__main__":
    unittest.main()
