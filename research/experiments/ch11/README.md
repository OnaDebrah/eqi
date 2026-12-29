# Chapter 11 replication and evidence record

## Historical input

Source: European Central Bank, ECB Data Portal, dataset EXR. D10 extract retrieved 2026-12-03. Rates are USD and GBP per EUR, nominal reference fixings, retained in original decimal precision. This is a retrospective snapshot without real-time vintage IDs. The decision clock is the following publication-day morning, prior to that day's fixing; the forecast ledger records the date of the last available fixing as origin. Weekends and TARGET closing days are not filled. No private records or transaction quotes are used. Derived log changes, forecasts and errors are the book authors' calculations.

- [Exact ECB CSV query](https://data-api.ecb.europa.eu/service/data/EXR/D.USD+GBP.EUR.SP00.A?startPeriod=2022-01-01&endPeriod=2023-12-31&format=csvdata)
- [ECB publication and quotation conventions](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html)
- [ESCB statistical reuse and attribution policy](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html)

The experiment uses publicly released ECB statistics under the quoted-source reuse policy. The CSV is a two-column selection reshaped from long to wide. Input SHA-256 is 4288f49536df10a506081ed804e57a88d895bd874ebedc78db7a2031a3f1b95b. The extract is not in this repository: `python datasets/scripts/get_data.py ecb` downloads and prepares it, and run.py checks its hash.

## Reproduction

From the repository root, with the project requirements installed:

    PYTHONPATH=evoquant/python python research/experiments/ch11/run.py
    make check

The runner uses the preserved extract offline and rewrites forecasts.csv and results.json. Forecast errors are actual minus each model column. The original run used Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1 and statsmodels 0.15.0 on x86_64. The prospective specifications are in protocol.md. After the first simulation the generic eigensolver in statsmodels emitted complex-cast warnings. The final implementation uses QR residual bases and real singular values for the same trace statistic. Both implementations gave identical rank counts on the registered draws. No model or evaluation grid changed.
