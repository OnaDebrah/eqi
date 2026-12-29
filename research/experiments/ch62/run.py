#!/usr/bin/env python3
"""C62-RAG-01: preregistered synthetic point-in-time QA architecture test."""
import json
import math
import random
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
N_REP = 20
N_QUERY = 500


def run_replication(seed):
    rng = random.Random(seed)
    rows = []
    start = time.perf_counter()
    for query_id in range(N_QUERY):
        answerable = rng.random() < 0.85
        available = answerable and rng.random() < 0.85
        retrieved = available and rng.random() < 0.90
        stale = 1000 + rng.randrange(100_000)
        delta = rng.choice([-1, 1]) * rng.randrange(1, 1000)
        current = stale + delta
        source_id = f"S{seed}-{query_id}"
        evidence = f"Fictional issuer reports {current} units for period P{query_id % 4}."

        prior_answer = True
        prior_correct = answerable and stale == current
        prior_citation_supported = False
        prior_abstention_correct = False

        grounded_answer = bool(retrieved)
        grounded_correct = grounded_answer and (current == stale + delta)
        grounded_citation_supported = grounded_answer and bool(source_id and evidence)
        grounded_abstention_correct = (not grounded_answer) and (not available)
        # If evidence was available but synthetic retrieval failed, abstention is
        # operationally safe but not a correct answer to an answerable item.
        rows.append({
            "answerable": answerable,
            "available": available,
            "prior_answer": prior_answer,
            "prior_correct": prior_correct,
            "prior_citation_supported": prior_citation_supported,
            "prior_abstention_correct": prior_abstention_correct,
            "grounded_answer": grounded_answer,
            "grounded_correct": grounded_correct,
            "grounded_citation_supported": grounded_citation_supported,
            "grounded_abstention_correct": grounded_abstention_correct,
            "prior_tokens": 42,
            "grounded_tokens": 42 + (190 if available else 70),
        })
    wall_seconds = time.perf_counter() - start

    def metrics(prefix):
        answer = [r[f"{prefix}_answer"] for r in rows]
        correct = [r[f"{prefix}_correct"] for r in rows]
        cited = [r[f"{prefix}_citation_supported"] for r in rows]
        abstain_correct = [r[f"{prefix}_abstention_correct"] for r in rows]
        answered = sum(answer)
        answerable_count = sum(r["answerable"] for r in rows)
        eligible_count = sum(r["available"] for r in rows)
        end_to_end = sum(
            (r[f"{prefix}_answer"] and r[f"{prefix}_correct"] and
             r[f"{prefix}_citation_supported"])
            or (not r[f"{prefix}_answer"] and r[f"{prefix}_abstention_correct"])
            for r in rows
        ) / N_QUERY
        no_evidence = sum(not r["available"] for r in rows)
        abstained_no_evidence = sum(
            not r[f"{prefix}_answer"] and not r["available"] for r in rows
        )
        return {
            "coverage": answered / N_QUERY,
            "exact_accuracy_answered_answerable": (
                sum(r[f"{prefix}_correct"] for r in rows if r["answerable"] and r[f"{prefix}_answer"])
                / max(1, sum(r[f"{prefix}_answer"] for r in rows if r["answerable"]))
            ),
            "citation_support": sum(cited) / max(1, answered),
            "abstention_precision_no_evidence": abstained_no_evidence / max(1, N_QUERY - answered),
            "abstention_recall_no_evidence": abstained_no_evidence / max(1, no_evidence),
            "end_to_end_resolution": end_to_end,
            "token_proxy_mean": statistics.mean(r[f"{prefix}_tokens"] for r in rows),
            "answerable_queries": answerable_count,
            "eligible_queries": eligible_count,
        }

    return {
        "prior_only": metrics("prior"),
        "asof_grounded": metrics("grounded"),
        "local_wall_seconds": wall_seconds,
    }


def mean_ci(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = 2.093024054 * sd / math.sqrt(len(values))  # t(.975, df=19)
    return {"mean": mean, "ci95": [mean - half, mean + half]}


def main():
    reps = [run_replication(6200 + i) for i in range(N_REP)]
    metrics = ["coverage", "exact_accuracy_answered_answerable",
               "citation_support", "abstention_precision_no_evidence",
               "abstention_recall_no_evidence", "end_to_end_resolution",
               "token_proxy_mean"]
    summary = {sys: {m: mean_ci([r[sys][m] for r in reps]) for m in metrics}
               for sys in ("prior_only", "asof_grounded")}
    summary["paired_end_to_end_difference_grounded_minus_prior"] = mean_ci([
        r["asof_grounded"]["end_to_end_resolution"] -
        r["prior_only"]["end_to_end_resolution"] for r in reps
    ])
    summary["local_wall_seconds_per_replication"] = mean_ci([
        r["local_wall_seconds"] for r in reps
    ])
    summary["replications"] = reps
    summary["scope"] = "Synthetic deterministic retrieval architecture; not an LLM benchmark."
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "replications"}, indent=2))


if __name__ == "__main__":
    main()
