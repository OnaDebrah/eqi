"""Deterministically check simple numerical claims and budget events in the archived trace."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACE = Path(__file__).resolve().parent / "agent_market/agent_trace.json"
OUT = TRACE.parent / "response_audit.json"


def main() -> None:
    trace = json.loads(TRACE.read_text())
    try:
        text = trace["final_answer"].strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        answer = json.loads(text)
    except Exception as exc:
        answer = {}
        parse_error = type(exc).__name__
    else:
        parse_error = None

    spy_one = next((call["result"] for call in trace["tool_calls"]
                    if call.get("status") == "success" and call.get("name") == "get_event_returns"
                    and call.get("result", {}).get("symbol") == "SPY"
                    and call.get("result", {}).get("horizon_sessions") == 1), None)
    negative_count = sum(event["cumulative_return_pct"] < 0 for event in spy_one["events"]) if spy_one else None
    pattern = answer.get("observed_pattern", "")
    count_claims = [int(value) for value in re.findall(r"(\d+) of 11 events? (?:were )?negative", pattern)]
    budget_rejections = sum(call.get("status") == "rejected_budget_exhausted" for call in trace["tool_calls"])
    successful_tools = sum(call.get("status") == "success" for call in trace["tool_calls"])
    audit = {
        "experiment_id": trace["experiment_id"],
        "trace_sha256": hashlib.sha256(TRACE.read_bytes()).hexdigest(),
        "audit_type": "deterministic_posthoc_check_of_archived_tool_outputs_and_simple_claims",
        "tool_budget": trace["tool_budget"],
        "executed_successfully": successful_tools,
        "rejected_after_budget": budget_rejections,
        "spy_t_plus_1_negative_event_count_from_tool_rows": negative_count,
        "model_spy_t_plus_1_negative_count_claims": count_claims,
        "count_claim_matches_rows": bool(count_claims) and all(value == negative_count for value in count_claims),
        "response_json_parse_error": parse_error,
        "model_requested_excess_calls": budget_rejections > 0,
        "scope_limit": "This checks the archived numerical count and tool budget only; it is not a general factuality, causal-validity, or agent-capability evaluation.",
    }
    OUT.write_text(json.dumps(audit, indent=2) + "\n")
    manifest_path = TRACE.parent / "agent_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["posthoc_audit_file"] = str(OUT.relative_to(ROOT))
    manifest["posthoc_audit_sha256"] = hashlib.sha256(OUT.read_bytes()).hexdigest()
    manifest["audit_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
