"""Walk-forward VaR/ES illustration on a diversified Yahoo ETF basket.

Run from the repository root with the usual PYTHONPATH. This supplements,
and does not replace, the controlled synthetic calibration study in run.py.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DATA = ROOT / "datasets/private/market-returns-market-pilot-20261212T152702Z-yahoo-only"
LOCAL_OUT = ROOT / "datasets/private/chapter34-market-risk-v1"
SYMBOLS = ["spy", "qqq", "iwm", "efa", "eem", "tlt", "ief", "lqd", "gld", "vnq", "dbc"]
WINDOW = 250
LEVELS = (0.95, 0.99)


def load_panel():
    prices = []
    for symbol in SYMBOLS:
        path = DATA / f"{symbol}_daily_returns.csv"
        df = pd.read_csv(path, parse_dates=["date"])
        prices.append(df.set_index("date")["yahoo_adj_close_total_return_basis"].rename(symbol.upper()))
    panel = pd.concat(prices, axis=1, join="inner").dropna()
    # Equal initial dollars, then hold fixed quantities. Adjusted closes provide
    # a retrospective total-return wealth series, not point-in-time prices.
    levels = panel.div(panel.iloc[0]).mean(axis=1)
    returns = levels.pct_change().dropna()
    return panel, levels, returns


def var_es(losses, alpha):
    q = float(np.quantile(losses, alpha, method="linear"))
    tail = losses[losses >= q]
    return q, float(tail.mean())


def kupiec_p(hits, probability):
    n = len(hits)
    x = int(np.sum(hits))
    if x == 0 or x == n:
        return 0.0 if (x == 0 and probability > 0) else 1.0
    phat = x / n
    lr = -2 * ((n-x)*np.log((1-probability)/(1-phat)) + x*np.log(probability/phat))
    return float(stats.chi2.sf(lr, 1))


def independence_p(hits):
    hits = np.asarray(hits, dtype=int)
    n00 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 0)))
    n01 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 1)))
    n10 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 0)))
    n11 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 1)))
    total = n00+n01+n10+n11
    if total == 0 or (n01+n11) == 0 or (n00+n10) == 0:
        return 1.0
    p = (n01+n11)/total
    p01 = n01/(n00+n01) if n00+n01 else p
    p11 = n11/(n10+n11) if n10+n11 else p
    def ll(a, b, p_):
        return a*np.log(max(1-p_, 1e-15)) + b*np.log(max(p_, 1e-15))
    lr = -2*(ll(n00+n10, n01+n11, p) - ll(n00,n01,p01) - ll(n10,n11,p11))
    return float(stats.chi2.sf(max(lr, 0), 1))


def tex_table(rows):
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Model & 95\% hits & 99\% hits & Kupiec $p$ & IND $p$ & ES ratio & $N$ " + r"\\",
             r"\midrule"]
    for row in rows:
        lines.append("{} & {:.2f}\\% & {:.2f}\\% & {:.3f} & {:.3f} & {:.2f} & {} ".format(*row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "market_summary.tex").write_text("\n".join(lines) + "\n")


def main():
    panel, levels, returns = load_panel()
    models = {"Historical": {a: [] for a in LEVELS}, "Normal": {a: [] for a in LEVELS}}
    es_forecasts = {"Historical": [], "Normal": []}
    realized = []
    dates = returns.index[WINDOW:]
    for i, date in enumerate(dates, start=WINDOW):
        sample = returns.iloc[i-WINDOW:i].to_numpy()
        losses = -sample
        mu, sd = float(sample.mean()), float(sample.std(ddof=1))
        for alpha in LEVELS:
            hvar, hes = var_es(losses, alpha)
            z = stats.norm.ppf(alpha)
            nvar = mu + sd*z
            nes = mu + sd*stats.norm.pdf(z)/(1-alpha)
            models["Historical"][alpha].append(hvar)
            models["Normal"][alpha].append(nvar)
            if alpha == .99:
                es_forecasts["Historical"].append(hes)
                es_forecasts["Normal"].append(nes)
        realized.append(float(-returns.loc[date]))
    realized = np.asarray(realized)
    forecasts = pd.DataFrame({"date": dates, "loss": realized})
    for name in models:
        for alpha in LEVELS:
            forecasts[f"{name}_{int(alpha*100)}"] = models[name][alpha]
    forecasts = forecasts.set_index("date")
    rows = []
    metric = {}
    for name in models:
        hits95 = (forecasts.loss > forecasts[f"{name}_95"]).to_numpy()
        hits99 = (forecasts.loss > forecasts[f"{name}_99"]).to_numpy()
        hit_tail = forecasts.loc[hits99, "loss"]
        hit_es = np.asarray(es_forecasts[name])[hits99]
        ratio = float(hit_tail.mean()/hit_es.mean()) if len(hit_tail) else float("nan")
        row = (name, 100*hits95.mean(), 100*hits99.mean(),
               kupiec_p(hits99, .01), independence_p(hits99), ratio, len(hits99))
        rows.append(row)
        metric[name] = {"hit_rate_95_pct": row[1], "hit_rate_99_pct": row[2],
                        "kupiec_99_p": row[3], "independence_99_p": row[4],
                        "realized_tail_mean_to_mean_forecast_es": row[5]}
    tex_table(rows)
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(LOCAL_OUT / "market_forecasts.csv", index_label="date")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.2]})
    axes[0].plot(levels.index, levels, color="#0072B2", lw=1.1)
    axes[0].set_ylabel("Wealth per initial dollar")
    axes[0].set_title("Equal-initial-dollar ETF basket and rolling one-day 99% risk forecasts")
    axes[0].grid(alpha=.25)
    axes[1].plot(forecasts.index, 100*forecasts.loss, color="#333333", lw=.55,
                 label="Realized loss")
    axes[1].plot(forecasts.index, 100*forecasts.Historical_99, color="#0072B2", lw=.9,
                 label="Historical VaR")
    axes[1].plot(forecasts.index, 100*forecasts.Normal_99, color="#D55E00", lw=.8,
                 label="Normal VaR")
    axes[1].set_ylabel("Daily loss / VaR (%)")
    axes[1].xaxis.set_major_locator(mdates.YearLocator(4))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].legend(ncol=3, loc="upper left", frameon=False)
    axes[1].grid(alpha=.25)
    for ax in axes:
        for year in (2008, 2020, 2022):
            ax.axvline(pd.Timestamp(f"{year}-01-01"), color="#888888", lw=.6, ls="--", alpha=.55)
    fig.tight_layout()
    fig.savefig(OUT / "market_var.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    manifest = {
        "data_source": "Yahoo Finance adjusted-close total-return histories, locally retained CSVs",
        "symbols": [s.upper() for s in SYMBOLS],
        "first_common_level_date": str(panel.index[0].date()),
        "last_common_level_date": str(panel.index[-1].date()),
        "first_evaluation_date": str(forecasts.index[0].date()),
        "last_evaluation_date": str(forecasts.index[-1].date()),
        "local_forecast_output": "datasets/private/chapter34-market-risk-v1/market_forecasts.csv",
        "window_sessions": WINDOW,
        "portfolio": "equal initial dollars, fixed quantities thereafter",
        "methods": "250-session rolling historical and normal VaR/ES; next session evaluated",
        "results": metric,
        "limitations": ["exploratory ETF sample, not a point-in-time security universe",
                        "retrospectively adjusted total-return prices",
                        "no transaction costs, financing, taxes, or liquidity adjustment",
                        "overlapping rolling estimates and one selected basket limit inference"],
    }
    (OUT / "market_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
