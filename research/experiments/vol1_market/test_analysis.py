"""Checks on made-up files in the provider's layout. No market data."""
import tempfile, unittest, zipfile
from pathlib import Path
import numpy as np
import analysis as A

M = np.array([y * 100 + m for y in range(1963, 2027) for m in range(1, 13)]); M = M[M <= 202610]
Q = ["Lo 20", "Qnt 2", "Qnt 3", "Qnt 4", "Hi 20"]


def table(cols, title):
    rows = ["Made-up data", "", title, "," + ",".join(cols)]
    rows += [f"{d}," + ",".join(f"{v[i]*100:.6f}" for v in cols.values()) for i, d in enumerate(M)]
    return "\n".join(rows + ["", "  Annual", "," + ",".join(cols), "1963," + ",".join("1" for _ in cols), ""])


def world(folder, premium, seed=1):
    g = np.random.default_rng(seed); n = M.size; z = lambda mu, s: g.normal(mu, s, n)
    mkt = z(.005, .04); drift = np.zeros((49, n))
    for t in range(1, n):
        drift[:, t] = .95 * drift[:, t-1] + g.normal(0, .004 * premium, 49)
    vw = "Average Value Weighted Returns -- Monthly"
    quint = lambda tilt: {q: mkt + .003 + (k - 2) * tilt + z(0, .01) for k, q in enumerate(Q)}
    p = .004 * premium
    fac = lambda: {"Mkt-RF": mkt, "SMB": z(0, .02), "HML": z(p, .02), "RMW": z(p, .02), "CMA": z(0, .02), "RF": np.full(n, .003)}
    low = quint(0); low["Lo 20"] = .5 * mkt + .003 + 2 * p + z(0, .005)
    d = {"industry": (dict((f"I{i}", mkt + .003 + drift[i] + z(0, .03)) for i in range(49)), vw),
         "factors": (fac(), ""), "momentum": ({"Mom": z(2 * p, .03)}, ""), "reversal": ({"ST_Rev": z(3 * p, .03)}, ""),
         "value": (quint(p), vw), "profit": (quint(p), vw), "variance": (low, vw),
         "dev_factors": (fac(), ""), "dev_momentum": ({"WML": z(2 * p, .03)}, "")}
    for k, (c, t) in d.items():
        with zipfile.ZipFile(Path(folder) / A.FILES[k], "w") as f:
            f.writestr("x.csv", table(c, t))


class Checks(unittest.TestCase):
    def build(self, premium, seed=1):
        with tempfile.TemporaryDirectory() as t:
            world(t, premium, seed); return A.load(t)

    def test_planted_premium_is_found(self):
        r = A.evaluate(self.build(1.5))
        self.assertEqual(len(r), 8)
        for k in r:
            if k != "C25-MKT-01":
                self.assertGreater(r[k]["main"]["primary"], 0, k)
        self.assertGreaterEqual(sum(v["verdict"] == "Supported" for v in r.values()), 5)

    def test_no_premium_is_rarely_supported(self):
        hits = sum(v["verdict"] == "Supported" for s in range(12) for v in A.evaluate(self.build(0, s)).values())
        self.assertLessEqual(hits, 2)

    def test_future_does_not_change_past(self):
        a = self.build(1); b = self.build(1); cut = int(np.searchsorted(M, 201506))
        for d, c in b.values():
            for k in c: c[k][cut:] = c[k][cut:] * -.5 + .01
        for name, t in A.tests(a).items():
            u = A.tests(b)[name]; i = int(np.searchsorted(t["dates"], t["start"])); n = int(np.searchsorted(t["dates"], 201506)) - i
            np.testing.assert_allclose(t["run"](i)[0][:n], u["run"](i)[0][:n], err_msg=name)

    def test_windows_costs_and_cash(self):
        data = self.build(1); r = A.evaluate(data); T = A.tests(data)
        for k, t in T.items():
            self.assertEqual(r[k]["main"]["from"], t["start"]); self.assertEqual(r[k]["main"]["to"], 202610)
            self.assertLess(r[k]["before"]["to"], t["start"])
        x = r["C27-MKT-01"]["main"]
        self.assertAlmostEqual(x["net0"]["mean"] - x["net10"]["mean"], .001 * x["traded_per_year"])
        # Benchmark equals the equal-weight mean less bills, computed independently.
        i = int(np.searchsorted(M, 201301)); ind = np.array(list(data["industry"][1].values()))
        np.testing.assert_allclose(T["C25-MKT-01"]["run"](i)[2], ind[:, i:].mean(0) - .003, atol=1e-9)
        # Momentum, independent recomputation of the first held month.
        j = int(np.searchsorted(M, 200001)); s = np.prod(1 + ind[:, j-13:j-1], axis=1); o = np.argsort(s)
        self.assertAlmostEqual(T["C26-MKT-01"]["run"](j)[0][0], ind[o[-9:], j].mean() - ind[o[:9], j].mean())
        # Trend, same check, with the uninvested part in bills.
        up = np.prod(1 + ind[:, i-12:i], axis=1) > 1
        self.assertAlmostEqual(T["C25-MKT-01"]["run"](i)[0][0], (ind[up, i] - .003).sum() / 49)

    def test_statistics(self):
        np.testing.assert_allclose(A.holm([.01, .04, .03]), [.03, .06, .06])
        import statsmodels.api as sm
        x = np.random.default_rng(3).normal(.01, .05, 200)
        fit = sm.OLS(x, np.ones(200)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        self.assertAlmostEqual(A.nw_mean(x)[0], float(fit.tvalues[0]), 6)

    def test_bad_files_are_refused(self):
        ok = table({"A": np.zeros(M.size)}, "Average Equal Weighted Returns -- Monthly")
        with self.assertRaises(ValueError): A.parse(ok, True)
        with self.assertRaises(ValueError): A.parse(ok.replace("196305,", "196306,", 1))
        d, c = A.parse(ok.replace("196304,0.000000", "196304,-99.99", 1)); self.assertTrue(np.isnan(c["A"][3]))


if __name__ == "__main__":
    unittest.main()
