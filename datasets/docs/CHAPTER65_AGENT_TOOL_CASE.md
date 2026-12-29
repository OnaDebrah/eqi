# Chapter 65 bounded agent tool-use case

## C65-AGENT-MKT-01

One DeepSeek Flash run analyzed the cached outputs of C64-MKT-EVENT-01 using two read-only functions: an event-study summary and per-event return retrieval for an approved symbol and horizon. The agent's task was to compare SPY/TLT around eleven 2022–2023 FOMC hikes, state whether the outputs supported a causal conclusion, and propose a next research step. It had a three-call tool budget and no market-data write, code execution, or order-entry capability.

In two API rounds, it requested five tools. The gateway executed three and denied two TLT detail requests at the budget. The model correctly identified that the event study was descriptive and recommended measuring a high-frequency policy surprise. A deterministic check found one factual error: the model said seven of eleven SPY session +1 returns were negative; the stored values show eight. The error makes the case useful as a concrete example of why an independent numeric verifier is needed.

The successful run used 3,634 total tokens. A preliminary attempt aborted with HTTP 400 because the gateway did not respond to every over-budget tool-call identifier; the corrected behavior and exclusion of that attempt from successful-run metrics are recorded in `research/experiments/ch65/agent_market/execution_notes.md`. The successful trace, inputs, outputs, model usage, and numerical audit are archived with the experiment. This is a single E3 case study, not a benchmark of model reliability or investment capability.

## Reproduction

The audit reruns locally without an API call:

```bash
python3 research/experiments/ch65/audit_market_agent.py
```

To make a new agent run, configure `DEEPSEEK_API_KEY` in `.env` or the environment and run:

```bash
.venv/bin/python research/experiments/ch65/run_market_agent.py
```

The agent runner reads only the cached Chapter 64 summary and event rows; it does not fetch new market data. A new run can use the configured API and will replace the archived successful trace, so retain the current trace first if you need to preserve this exact result.
