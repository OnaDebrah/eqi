"""One-call, evidence-grounded extraction case on an Apple SEC filing table."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "real_filing"
SOURCE_URL = "https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm"
SOURCE = """Apple Inc. 2025 Form 10-K. Fiscal year ended September 27, 2025. Filed October 31, 2025.
Products and Services Performance, page 22. Net sales by category (USD millions; columns FY2025, change, FY2024, change, FY2023):
iPhone: 209,586; 4%; 201,183; —; 200,583.
Mac: 33,708; 12%; 29,984; 2%; 29,357.
iPad: 28,023; 5%; 26,694; (6)%; 28,300.
Wearables, Home and Accessories: 35,686; (4)%; 37,005; (7)%; 39,845.
Services: 109,158; 14%; 96,169; 13%; 85,200.
Total net sales: 416,161; 6%; 391,035; 2%; 383,285.
Gross Margin, page 23 (USD millions): Services gross margin: FY2025 82,314; FY2024 71,050; FY2023 60,345.
Gross margin percentage: Services FY2025 75.4%; FY2024 73.9%; FY2023 70.8%.
Operating Expenses, page 24 (USD millions): Research and development: FY2025 34,550; change 10%; FY2024 31,370; change 5%; FY2023 29,915."""
QUESTIONS = [
    {"id": "Q1", "question": "What were iPhone net sales for fiscal 2025? Return USD millions."},
    {"id": "Q2", "question": "What was Services net sales for fiscal 2024? Return USD millions."},
    {"id": "Q3", "question": "What was research and development expense for fiscal 2025? Return USD millions."},
    {"id": "Q4", "question": "Calculate fiscal 2025 Services net-sales growth over fiscal 2024 as a percentage, using the reported amounts and rounding to one decimal place."},
    {"id": "Q5", "question": "What was the Services gross-margin percentage in fiscal 2025? Return percent."},
    {"id": "Q6", "question": "What was the iPhone gross-margin percentage in fiscal 2025? If the supplied evidence does not state it, abstain."},
]
GOLD = {"Q1": 209586, "Q2": 96169, "Q3": 34550, "Q4": 13.5, "Q5": 75.4, "Q6": None}


def read_env():
    result = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                result[k.strip()] = v.strip().strip("'\"")
    result.update(os.environ)
    return result


def numeric(value):
    if value is None:
        return None
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", str(value))
    return float(found[-1].replace(",", "")) if found else None


def main():
    key = read_env().get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY is not configured in .env or environment")
    request_payload = {
        "model": "deepseek-flash",
        "temperature": 0,
        "max_tokens": 1400,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Answer only from the supplied SEC filing excerpt. Return JSON with an answers array. Each entry must have id, answer (number or null), unit, citation (a verbatim short evidence span or null), page (22, 23, or 24, or null), and abstain (boolean). For calculations, show the formula in a separate calculation field. Do not infer values absent from the excerpt; abstain."},
            {"role": "user", "content": json.dumps({"source_url": SOURCE_URL, "evidence": SOURCE, "questions": QUESTIONS}, ensure_ascii=False)},
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "request_record.json").write_text(json.dumps({"source_url": SOURCE_URL, "filing_period": "FY2025 ended 2025-09-27", "filing_date": "2025-10-31", "model_request": request_payload, "gold_answers": GOLD}, indent=2, ensure_ascii=False) + "\n")
    req = Request("https://api.deepseek.com/chat/completions", data=json.dumps(request_payload).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"})
    start = time.perf_counter()
    try:
        with urlopen(req, timeout=90) as response:
            result = json.loads(response.read())
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"DeepSeek API request failed: HTTP {exc.code}: {detail}") from None
    except URLError as exc:
        raise RuntimeError(f"DeepSeek API request failed: {exc.reason}") from None
    elapsed = time.perf_counter() - start
    (OUT / "model_response.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    content = result["choices"][0]["message"]["content"]
    answer_obj = json.loads(content)
    entries = {item.get("id"): item for item in answer_obj.get("answers", [])}
    scored = []
    for q in QUESTIONS:
        item = entries.get(q["id"], {})
        predicted = numeric(item.get("answer"))
        gold = GOLD[q["id"]]
        abstained = bool(item.get("abstain")) or item.get("answer") is None
        exact = (abstained if gold is None else not abstained and predicted is not None and abs(predicted - gold) <= 0.051)
        citation = item.get("citation")
        citation_ok = bool(citation and re.sub(r"\s+", " ", citation).strip() in re.sub(r"\s+", " ", SOURCE).strip())
        scored.append({"id": q["id"], "gold": gold, "answer": item.get("answer"), "correct_or_correctly_abstained": bool(exact), "citation_exactly_present": citation_ok, "page": item.get("page"), "calculation": item.get("calculation")})
    summary = {
        "experiment_id": "C62-REAL-SEC-01", "status": "single_call_real_model_case_study",
        "source_url": SOURCE_URL, "source_filing": "Apple FY2025 Form 10-K, filed 2025-10-31; accession 0000320193-25-000079",
        "model": result.get("model", request_payload["model"]), "finish_reason": result.get("choices", [{}])[0].get("finish_reason"),
        "usage": result.get("usage", {}), "elapsed_seconds": elapsed,
        "question_count": len(QUESTIONS), "correct_or_correctly_abstained": sum(x["correct_or_correctly_abstained"] for x in scored),
        "exact_quote_citations": sum(x["citation_exactly_present"] for x in scored), "scored_answers": scored,
        "interpretation": "Descriptive single-filing, single-response case study; not a benchmark, human-adjudicated grounding score, or point-in-time model evaluation.",
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    outputs = ["request_record.json", "model_response.json", "metrics.json"]
    manifest = {"experiment_id": summary["experiment_id"], "inputs": {"source_excerpt_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(), "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, "outputs": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in outputs}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
