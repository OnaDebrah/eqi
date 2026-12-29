# Chapter 64 event-time illustration

## C64-MKT-EVENT-01

This descriptive study aligns SPY and TLT adjusted daily closes to the eleven FOMC rate-hike announcement dates from March 2022 through July 2023. The date list and basis-point changes are archived in `research/experiments/ch64/event_dates.csv`. Federal Reserve sources: [historical target-rate actions](https://www.federalreserve.gov/fomc/fundsrate.htm) and [meeting calendars, statements, and minutes](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm).

Prices come from the cached Yahoo Finance daily-bar snapshot `market-pilot-20261212T152702Z`. For each date and instrument, adjusted closes are normalized by the prior trading session's adjusted close. The figure plots event paths from session -5 through +5, the mean, and the 10th–90th percentile range across events. Summary CAR values span the event date through session +1 and +5. The event date's daily bar includes the entire session, including hours before the scheduled announcement.

## Results

| ETF | Events | Mean CAR [0,+1] | Mean CAR [0,+5] | Event-level 10th–90th percentile [0,+5] |
|---|---:|---:|---:|---:|
| SPY | 11 | -0.48% | -0.22% | -3.53% to +4.46% |
| TLT | 11 | +0.02% | -0.74% | -3.48% to +1.78% |

The event-level medians at +5 were +0.49% for SPY and -1.25% for TLT. Heterogeneity is prominent, and these statistics do not estimate a causal effect. Rate decisions respond to economic conditions, the target-rate change is not the unexpected policy component, and the daily bars mix pre-announcement and post-announcement information. The eleven dates come from one tightening cycle and are not independent replications. No counterfactual, risk-adjusted abnormal return, or investable strategy is claimed. Evidence grade: E3 descriptive illustration.

## Reproduction

```bash
MPLCONFIGDIR=/tmp/mpl-ch64 .venv/bin/python research/experiments/ch64/run_event_illustration.py
```

The script uses cached price data and the checked-in event-date list. It makes no network request and requires no provider credentials. It writes the event-level paths, summary table, figure, metrics, and input/output hash manifest to `research/experiments/ch64/event_illustration/`.
