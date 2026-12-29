"""Execute the fixed Chapter 11 historical and simulation protocols."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.coint_tables import c_sjt
from evoquant.econometrics import autoregressive_forecast, filter_step, johansen_trace_pair

ROOT = Path(__file__).resolve().parent


def forecasts(history):
    usd = history[:, 0]
    scale = np.var(usd, ddof=1)
    mean, variance = usd[0], scale
    for observation in usd[1:]:
        mean, variance = filter_step(mean, variance, observation, phi=1,
                                     intercept=0, q=.1*scale, r=scale)
    return dict(zero=0., average=usd.mean(),
                arima=autoregressive_forecast(history[:, :1])[0],
                var=autoregressive_forecast(history)[0], state=mean)


def score(errors, baseline):
    differential = errors**2 - baseline**2
    centered = differential - differential.mean()
    n = len(errors)
    long_run = centered @ centered / n
    for lag in range(1, 6):
        long_run += 2*(1-lag/6)*(centered[lag:] @ centered[:-lag])/n
    half = 1.96*np.sqrt(max(0, long_run)/n)
    return dict(rmse=np.sqrt(np.mean(errors**2)), mae=np.abs(errors).mean(),
                delta=differential.mean(), lower=differential.mean()-half,
                upper=differential.mean()+half)


def historical():
    path = ROOT / "ecb_fx.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "4288f49536df10a506081ed804e57a88d895bd874ebedc78db7a2031a3f1b95b":
        raise ValueError("FX extract differs from the registered snapshot")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    dates = [row["date"] for row in rows]
    if dates != sorted(set(dates)):
        raise ValueError("fixings must be unique and chronological")
    levels = np.array([[float(row[k]) for k in ("USD", "GBP")] for row in rows])
    changes = 10000*np.diff(np.log(levels), axis=0)
    output = []
    for i in range(120, len(changes)):
        if dates[i+1].startswith("2023"):
            predictions = forecasts(changes[i-120:i])
            actual = changes[i, 0]
            errors = {f"{model}_error": actual-value for model, value in predictions.items()}
            output.append(dict(origin=dates[i], target=dates[i+1], actual=actual,
                               **predictions, **errors))
    with (ROOT / "forecasts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    actual = np.array([row["actual"] for row in output])
    scores = {model: score(actual-[row[model] for row in output], actual)
              for model in predictions}
    return dict(n=len(output), start=output[0]["target"], end=output[-1]["target"],
                sha256=digest, scores=scores)


def rank_experiment():
    rng = np.random.default_rng(11001)
    counts = {}
    for case in ("independent", "equilibrium"):
        rejection = 0
        ranks = [0, 0, 0]
        for _ in range(100):
            x = rng.normal(size=200).cumsum()
            shocks = rng.normal(size=200)
            if case == "independent":
                y = shocks.cumsum()
            else:
                spread = shocks.copy()
                spread[0] /= np.sqrt(1-.6**2)
                for i in range(1, len(spread)):
                    spread[i] += .6*spread[i-1]
                y = x + spread
            rejection += int(coint(y, x, trend="c", maxlag=1, autolag=None)[1] < .05)
            trace = johansen_trace_pair(np.column_stack((x, y)))
            rank = 0
            while rank < 2 and trace[rank] > c_sjt(2-rank, 0)[1]:
                rank += 1
            ranks[rank] += 1
        counts[case] = dict(engle_granger_rejections=rejection, johansen_ranks=ranks)
    return counts


if __name__ == "__main__":
    results = dict(fx=historical(), synthetic=rank_experiment())
    (ROOT / "results.json").write_text(json.dumps(results, indent=2)+"\n")
