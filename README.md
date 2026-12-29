# eqi

The code for the book ***The Evolution of Quantitative Investing*** by Onassis Debrah: the
EvoQuant library, in Python and C++, and the experiments behind the chapters.

The repository holds code, experiment protocols, summary results and the solutions to the
book's exercises. It does not hold the book's text or any market data. You download the data
yourself with one command.

> For study and research only. Nothing here is investment advice, and past results do not
> guarantee future results. Most market examples use today's surviving tickers and assumed costs.

## Set up

You need Python 3.12 or later. For the C++ code you also need CMake 3.20 and a C++20 compiler.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
make check                         # Python and C++ tests; no internet or data needed
```

`make python-test` runs the Python tests alone. The Chapter 12 experiment needs one more
package: `pip install -e ".[chapter12]"`.

## Use the library

```python
from evoquant.pricing.black_scholes import price

price(100, 105, 0.20, 0.5, 0.03)   # call: spot, strike, volatility, years, rate
```

| Folder | Contents |
|---|---|
| `evoquant/python/evoquant/` | the Python library |
| `evoquant/cpp/include/evoquant/` | the C++ headers |
| `evoquant/tests/`, `evoquant/cpp/tests/` | tests, which also show how each function is called |
| `research/experiments/` | protocol, script and recorded results for each chapter |
| `datasets/scripts/` | the data command and the studies built on it |
| `datasets/docs/` | method and limits of each market illustration |
| `solutions/solutions.pdf` | worked solutions to the exercises in all three volumes |
| `scripts/recorded_charts.py` | draws ten of the book's charts, as LaTeX, from the recorded results |

### Errors

Bad arguments raise `ValueError`. The library's own errors are in `evoquant.errors`:

| Error | Raised when | Also caught by |
|---|---|---|
| `InputError` | data passed to a checked solver is missing or unusable | `ValueError` |
| `SolverError` | a solver fails | `RuntimeError` |
| `ConvergenceError` | a solver stops before its tolerance; a kind of `SolverError` | `RuntimeError` |
| `NumericalError` | a result overflows or is not finite | `FloatingPointError` |
| `ProviderError` | a download fails | `RuntimeError` |

`except EvoQuantError` catches all five, but not a plain `ValueError`.

For your own data, use the portfolio solvers in `evoquant.strategies.checked`: `robust_weights`,
`erc_weights`, `inverse_vol` and `scenario_weights`. They raise an error when a value is missing or
the answer is not close enough to the best one. The functions of the same name in `robust` and
`risk_parity` do not; they are kept unchanged because the recorded market tests depend on them.

### Logging

The library logs nothing until you ask. API keys are never logged.

```python
from evoquant.logs import enable_logging

enable_logging()                               # on the screen
enable_logging("DEBUG", file="evoquant.log")   # more detail, added to a file
```

## Get market data

```bash
python datasets/scripts/get_data.py list           # the sets, their tickers and chapters
python datasets/scripts/get_data.py etfs pairs     # download some sets
python datasets/scripts/get_data.py all            # every set that needs no key
python datasets/scripts/get_data.py prices MSFT    # any ticker, as a CSV file
```

Yahoo Finance is the default source. For the price sets you can choose another:

```bash
python datasets/scripts/get_data.py etfs --provider alpaca
python datasets/scripts/get_data.py etfs --provider csv --from my_prices/
```

Add `--log downloads.log` to keep a dated record of what was downloaded and what failed.

- **Alpaca** needs keys, and its history starts in 2016, too late for some of the studies.
- **csv** accepts files from any provider: one `SYMBOL.csv` per ticker with the columns `Date`,
  `Open`, `High`, `Low`, `Close`, `Adj Close` and `Volume`. `Adj Close` must include dividends and splits.
- The `fx`, `gdp`, `quotes`, `trades` and `news` sets need free or paid keys. Copy `.env.example`
  to `.env` and fill in the ones you want.
- A wrong ticker stops with a message, and a set is saved only when all of it has arrived.
- The data belongs to its providers. Read their terms before you share it or use it commercially.
  Git ignores everything you download.

## Run an experiment

Experiments on simulated data run as they are:

```bash
python research/experiments/ch25/run.py
```

Experiments on market data need their set first:

| Chapter | Data set | Script in `research/experiments/` |
|---|---|---|
| 11 | `ecb` | `ch11/run.py` |
| 15 | `capm` | `ch15/run.py datasets/raw/french-capm` |
| 26 | `etfs` | `datasets/scripts/run_multiasset_tsmom.py`, then `plot_chapter26_momentum.py` there |
| 26 | `sectors` | `datasets/scripts/run_sector_momentum.py` |
| 28 | `sectors` | `datasets/scripts/run_pairs_market_experiment.py` |
| 28 | `pairs` | `ch28/scan_candidate_pairs.py`, `run_structural_walkforward.py`, `run_kalman_market.py`, `plot_market_illustration.py` |
| 29 | `styles` | `ch29/run_etf_proxy.py` |
| 30 | `fx` | `ch30/run_fx_market_illustration.py` |
| 31, 32, 34, 35 | `etfs` | `chNN/run_market_illustration.py` |
| 33 | `sectors` | `ch33/run_market_illustration.py` |
| 36 | `etfs` | `run_multiasset_tsmom.py` as for Chapter 26, then `ch36/run_market_illustration.py` |
| 37, 38, 46 | `etfs` | `chNN/run_market_illustration.py` |
| 39 | `hourly` | `ch39/run_market_illustration.py` |
| 40, 41 | `quotes`, `trades` | `chNN/run_market_illustration.py` |
| 43 | `gdp` | `ch43/run_alfred_pit.py` |
| 47 | `etfs` | `ch47/run_market_validation.py` |
| 48 | `etfs` | `ch48/run_market_walkforward.py` |
| 49 | `etfs` | `ch49/run_market_features.py` |
| 50 | `etfs` | `ch50/run_market_regularization.py` |
| 51, 55-59 | `pairs` | `chNN/run_market.py` |
| 52-54, 60 | `etfs` | `chNN/run_market.py` |
| 61 | `apple`, `pairs`, `news` | `ch61/run_market_illustration.py` |
| 63 | `etfs` | `ch63/run_market_illustration.py` |
| 64 | `etfs` | `ch64/run_event_illustration.py` |
| 66 | `etfs` | `ch66/run_market_fedavg.py` |
| 68 | `etfs` | `ch68/run_market_search.py` |
| 69 | `etfs` | `ch69/run_market_allocation.py` |
| Volume tests | `french` | `run_volume_tests.py 1` (or `2`, `3`) |

**Your numbers may differ a little from the book.** Yahoo changes its adjusted prices after each
dividend, Kenneth French revises his files, and Yahoo keeps only two years of hourly bars.
Most figures move in the fourth digit or later; the selection rules and learned models of Chapters 47,
51, 52 and 59 move more, because a tiny price change can flip a trade. The
price sets stop on 2026-12-11, as in the book. A script writes over its recorded results, so
`git diff` shows you what changed.

Chapters 62, 63 and 65 include recorded answers from a language model. Repeating those calls
needs a DeepSeek key and costs money; the recorded answers are in the repository.

## License

The code is under the [MIT License](LICENSE). The license does not cover the book,
`solutions/solutions.pdf` or any data you download. The solutions are © 2027 Onassis Debrah, all rights
reserved: readers of the book may download them free for their own study.
