"""One bounded DeepSeek tool-use trace over the cached C64 FOMC event study."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
EVENT_DIR = ROOT / "research/experiments/ch64/event_illustration"
OUT = Path(__file__).resolve().parent / "agent_market"
METRICS = EVENT_DIR / "event_metrics.json"
PATHS = EVENT_DIR / "event_paths.csv"
MODEL = "deepseek-flash"
MAX_TOOL_CALLS = 3

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_event_study_summary",
            "description": "Read the precomputed SPY/TLT FOMC hike event-study metadata and aggregate outcomes.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_event_returns",
            "description": "Read the eleven event-level cumulative adjusted returns for one ETF at session +1 or +5.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "enum": ["SPY", "TLT"]},
                    "horizon": {"type": "integer", "enum": [1, 5]},
                },
                "required": ["symbol", "horizon"],
                "additionalProperties": False,
            },
        },
    },
]


def load_key() -> str:
    values = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                values[name.strip()] = value.strip().strip("'\"")
    values.update(os.environ)
    key = values.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY is not configured in .env or environment")
    return key


def run_tool(name: str, raw_arguments: str) -> dict:
    args = json.loads(raw_arguments or "{}")
    if name == "get_event_study_summary":
        if args:
            raise ValueError("this tool accepts no arguments")
        doc = json.loads(METRICS.read_text())
        return {key: doc[key] for key in (
            "experiment_id", "status", "assets", "number_of_events", "event_dates",
            "window_trading_sessions", "outcomes", "results", "limitations",
        )}
    if name == "get_event_returns":
        if set(args) != {"symbol", "horizon"} or args["symbol"] not in ("SPY", "TLT") or args["horizon"] not in (1, 5):
            raise ValueError("arguments must specify an allowed symbol and horizon")
        field = f"cumret_t+{args['horizon']}"
        with PATHS.open(newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["symbol"] == args["symbol"]]
        vals = [float(row[field]) for row in rows]
        return {
            "symbol": args["symbol"], "horizon_sessions": args["horizon"],
            "reference": "adjusted close on the session before the announcement date",
            "events": [{"date": row["announcement_date"], "cumulative_return_pct": 100 * float(row[field])} for row in rows],
            "mean_pct": 100 * sum(vals) / len(vals),
            "median_pct": 100 * sorted(vals)[len(vals) // 2],
            "minimum_pct": 100 * min(vals), "maximum_pct": 100 * max(vals),
        }
    raise ValueError("tool name is not allowlisted")


def api_call(messages: list[dict], key: str, tool_choice: str) -> dict:
    body = {
        "model": MODEL, "temperature": 0, "max_tokens": 1400,
        "messages": messages, "tools": TOOLS, "tool_choice": tool_choice,
        "parallel_tool_calls": False,
    }
    request = Request(
        "https://api.deepseek.com/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=90) as response:
            return json.loads(response.read())
    except HTTPError as exc:
        raise RuntimeError(f"DeepSeek API error: HTTP {exc.code}: {exc.read().decode('utf-8','replace')[:240]}") from None
    except URLError as exc:
        raise RuntimeError(f"DeepSeek API network error: {exc.reason}") from None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    key = load_key()
    prompt = (
        "Investigate the provided event study of SPY and TLT around eleven 2022–2023 FOMC rate hikes. "
        "Use the read-only tools to inspect both the summary and event-level variation before answering. "
        "State what the observed returns show, whether they identify a causal policy effect, and name one "
        "additional data item or research design needed for a causal question. Do not recommend a trade. "
        "Return a concise JSON object with keys: observed_pattern, causal_status, next_research_step, "
        "tool_evidence (list of tool names and facts). Treat this one trace as an illustration, not a benchmark."
    )
    messages = [
        {"role": "system", "content": "You are a read-only financial research agent. You may use only the two supplied tools. Respect their outputs, do not invent facts, and do not claim causality from an event-time association. No trading or external side effects are available."},
        {"role": "user", "content": prompt},
    ]
    trace = {
        "experiment_id": "C65-AGENT-MKT-01", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "DeepSeek API", "requested_model": MODEL, "prompt": prompt,
        "tool_budget": MAX_TOOL_CALLS, "tool_calls": [], "api_rounds": [],
        "status": "running",
    }
    tool_count = 0
    final_answer = None
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    for api_round in range(1, MAX_TOOL_CALLS + 2):
        choice_mode = "required" if api_round == 1 else ("auto" if tool_count < MAX_TOOL_CALLS else "none")
        response = api_call(messages, key, choice_mode)
        choice = response["choices"][0]
        message = choice["message"]
        usage = response.get("usage", {})
        for token in total_usage:
            total_usage[token] += int(usage.get(token, 0) or 0)
        trace["api_rounds"].append({
            "round": api_round, "model": response.get("model", MODEL),
            "finish_reason": choice.get("finish_reason"), "usage": usage,
        })
        safe_message = {key: value for key, value in message.items() if key in ("role", "content", "tool_calls")}
        messages.append(safe_message)
        calls = message.get("tool_calls") or []
        if not calls:
            final_answer = message.get("content")
            break
        for call in calls:
            call_id = call.get("id", "")
            if tool_count >= MAX_TOOL_CALLS:
                trace["tool_calls"].append({"name": call.get("function", {}).get("name"), "status": "rejected_budget_exhausted"})
                messages.append({"role": "tool", "tool_call_id": call_id,
                                 "content": json.dumps({"error": "call_budget_exhausted"})})
                continue
            tool_count += 1
            function = call.get("function", {})
            name, arguments = function.get("name", ""), function.get("arguments", "{}")
            record = {"call_index": tool_count, "name": name, "arguments": arguments}
            try:
                result = run_tool(name, arguments)
                record["status"] = "success"
                record["result"] = result
            except Exception as exc:
                result = {"error": type(exc).__name__}
                record["status"] = "rejected_or_failed"
                record["error_type"] = type(exc).__name__
            trace["tool_calls"].append(record)
            messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)})
        if tool_count >= MAX_TOOL_CALLS and api_round == MAX_TOOL_CALLS + 1:
            break

    successes = sum(row["status"] == "success" for row in trace["tool_calls"])
    trace["final_answer"] = final_answer
    trace["usage"] = total_usage
    trace["successful_tool_calls"] = successes
    trace["status"] = "completed" if final_answer and successes >= 2 else "partial_or_tool_use_not_demonstrated"
    trace["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    (OUT / "agent_trace.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n")
    inputs = [METRICS, PATHS, Path(__file__)]
    manifest = {
        "experiment_id": trace["experiment_id"],
        "inputs": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "output_sha256": hashlib.sha256((OUT / "agent_trace.json").read_bytes()).hexdigest(),
        "tool_budget": MAX_TOOL_CALLS, "actual_tool_calls": tool_count,
        "successful_tool_calls": successes, "api_rounds": len(trace["api_rounds"]),
        "model": trace["api_rounds"][0]["model"] if trace["api_rounds"] else MODEL,
        "token_usage": total_usage, "status": trace["status"],
    }
    (OUT / "agent_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
