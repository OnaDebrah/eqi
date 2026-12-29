# C65-AGENT-MKT-01 execution notes

The first preliminary API run aborted with HTTP 400 after the model emitted multiple tool calls and the gateway failed to return a tool response for every call identifier. The error was corrected so the gateway now returns a `call_budget_exhausted` tool response for every blocked action without executing it. The preliminary run did not produce an archived final answer and is excluded from the successful trace metrics; it had no order-entry or other external-side-effecting tools.

The archived successful trace used two DeepSeek API rounds. The model requested five read-only tool actions; three were executed and two TLT detail calls were rejected at the three-call limit. The final model response is archived exactly as returned. `audit_market_agent.py` independently recounts the SPY session +1 values: eight negative returns, while the model text says seven. This count mismatch is a verified response error, not a benchmark estimate.

The 3,634-token figure in `agent_manifest.json` covers only the successful trace. No API key is stored in the experiment artifacts. The cached event-study data are from C64-MKT-EVENT-01; no Yahoo data are copied into this directory.
