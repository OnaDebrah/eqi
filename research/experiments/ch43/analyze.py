#!/usr/bin/env python3
"""Run the preregistered synthetic point-in-time data failure study."""
from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 430043
N = 1000
NQ = 20
START = date(2010, 3, 31)
OUT = Path(__file__).parent


def qdate(k: int) -> date:
    # 91-day intervals keep the fixture simple; this is not an exchange calendar.
    return START + timedelta(days=91 * k)


def run() -> dict:
    rng = random.Random(SEED)
    facts: dict[tuple[int, int], dict] = {}
    for sid in range(N):
        level = rng.gauss(0.0, 1.0)
        for year in range(5):
            period_end = date(2010 + year, 12, 31)
            availability = period_end + timedelta(days=rng.randint(25, 100))
            revision = availability + timedelta(days=rng.randint(180, 400))
            first = level + rng.gauss(0.0, 0.4) + year * 0.03
            revised = first + rng.gauss(0.0, 0.25)
            facts[(sid, year)] = {
                "period_end": period_end,
                "availability": availability,
                "revision": revision,
                "first": first,
                "revised": revised,
            }

    naive_total = naive_unavailable = asof_total = 0
    revision_visible = revision_changed = 0
    for sid in range(N):
        for k in range(NQ):
            decision = qdate(k)
            year = min(4, max(0, decision.year - 2010))
            candidates = [facts[(sid, y)] for y in range(year + 1)
                          if facts[(sid, y)]["period_end"] <= decision]
            if not candidates:
                continue
            # Naive selection keys on fiscal event time; valid selection additionally
            # requires that the disclosure has reached the information set.
            naive = max(candidates, key=lambda x: x["period_end"])
            naive_total += 1
            naive_unavailable += naive["availability"] > decision
            eligible = [x for x in candidates if x["availability"] <= decision]
            if eligible:
                asof_total += 1
                first = max(eligible, key=lambda x: x["period_end"])
                if first["revision"] <= decision:
                    revision_visible += 1
                    revision_changed += first["revised"] != first["first"]

    # Quarterly simple returns and an adverse terminal delisting return. Delisting
    # hazard rises after a negative quarter, making censoring informative by design.
    rr = random.Random(SEED + 1)
    cumulative = []
    survivors = []
    delisted = 0
    for _sid in range(N):
        wealth = 1.0
        alive = True
        for _q in range(NQ):
            ret = rr.gauss(0.012, 0.075)
            if rr.random() < (0.008 if ret >= 0 else 0.035):
                wealth *= 0.5  # stipulated -50% terminal return, not missing data
                alive = False
                delisted += 1
                break
            wealth *= 1 + ret
        cumulative.append(wealth - 1)
        if alive:
            survivors.append(wealth - 1)

    return {
        "experiment": "C43-DATA-01",
        "seed": SEED,
        "entities": N,
        "decision_dates": NQ,
        "naive_fact_observations": naive_total,
        "naive_unavailable_observations": naive_unavailable,
        "naive_unavailable_share": naive_unavailable / naive_total,
        "valid_asof_fact_observations": asof_total,
        "valid_asof_unavailable_observations": 0,
        "visible_revisions": revision_visible,
        "visible_revisions_with_changed_values": revision_changed,
        "initial_cohort_mean_cumulative_return": sum(cumulative) / len(cumulative),
        "survivor_count": len(survivors),
        "delisted_count": delisted,
        "survivor_only_mean_cumulative_return": sum(survivors) / len(survivors),
        "terminal_delisting_return": -0.5,
        "limitations": "stylized synthetic fixture; no real-market inference",
    }


if __name__ == "__main__":
    result = run()
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
