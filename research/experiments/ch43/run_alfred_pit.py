"""Compare initial-release and latest FRED/ALFRED real-GDP observations.

Run with ``--fetch`` to create the ignored local raw snapshot from FRED_API_KEY
in .env or the process environment. Without ``--fetch``, rebuild summaries from
that snapshot. The comparison illustrates revisions; it is not a trading test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "datasets/raw/chapter43-alfred-gdp-20261212"
SERIES = "A191RL1Q225SBEA"  # Real GDP: percent change from preceding quarter, SAAR
START, END = "2000-01-01", "2025-12-31"


def get_api_key() -> str:
    values = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    values.update(os.environ)
    key = values.get("FRED_API_KEY")
    if not key:
        raise SystemExit("FRED_API_KEY is not configured in .env or environment")
    return key


def fetch() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "evoquant/python"))
    from evoquant.data import FREDClient

    client = FREDClient(api_key=get_api_key())
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    records, items = {}, []
    as_of = datetime.now(timezone.utc).date().isoformat()
    for label, output_type in (("initial_release", 4), ("latest_vintage", 1)):
        realtime_start = "1776-07-04" if label == "initial_release" else as_of
        realtime_end = "9999-12-31" if label == "initial_release" else as_of
        result = client.series_observations(
            SERIES, START, END, realtime_start=realtime_start,
            realtime_end=realtime_end, output_type=output_type)
        payload = {"provider": result.provider, "series_id": SERIES,
                   "label": label, "fetched_at_utc": result.fetched_at.isoformat(),
                   "request_parameters": dict(result.request_parameters),
                   "payload": result.payload}
        path = SNAPSHOT / f"{label}.json"
        path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        records[label] = {"path": path.name,
                          "rows": len(result.payload.get("observations", [])),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        items.append(payload)
    manifest = {"snapshot_id": SNAPSHOT.name, "provider": "FRED/ALFRED",
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "series_id": SERIES, "observation_window": [START, END],
                "as_of_date": as_of,
                "interpretation": "initial-release-only observations versus values as of the retrieval date",
                "rights_note": "local experimental use; do not redistribute source data",
                "records": records}
    (SNAPSHOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(records, indent=2))


def series_from(path: Path) -> pd.Series:
    payload = json.loads(path.read_text())["payload"]["observations"]
    frame = pd.DataFrame(payload)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"]).drop_duplicates("date", keep="last")
    return frame.set_index(pd.PeriodIndex(frame["date"], freq="Q"))["value"].sort_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    first = series_from(SNAPSHOT / "initial_release.json")
    latest = series_from(SNAPSHOT / "latest_vintage.json")
    common = pd.concat([first.rename("initial"), latest.rename("latest")], axis=1).dropna()
    if common.empty:
        raise RuntimeError("No common valid FRED observations in the retained snapshots")
    common["revision_pp"] = common.latest - common.initial
    initial_sign = np.sign(common.initial)
    latest_sign = np.sign(common.latest)
    sign_changes = int(((initial_sign != latest_sign) & (initial_sign != 0) & (latest_sign != 0)).sum())
    metrics = {"snapshot": str(SNAPSHOT.relative_to(ROOT)), "series_id": SERIES,
               "series_description": "Real Gross Domestic Product: Percent Change from Preceding Quarter, Seasonally Adjusted Annual Rate",
               "common_observations": int(len(common)),
               "first_observation": str(common.index.min()), "last_observation": str(common.index.max()),
               "mean_absolute_revision_percentage_points": float(common.revision_pp.abs().mean()),
               "median_absolute_revision_percentage_points": float(common.revision_pp.abs().median()),
               "p90_absolute_revision_percentage_points": float(common.revision_pp.abs().quantile(.9)),
               "maximum_absolute_revision_percentage_points": float(common.revision_pp.abs().max()),
               "sign_changes_initial_to_latest": sign_changes,
               "largest_revision_period": str(common.revision_pp.abs().idxmax()),
               "largest_revision_percentage_points": float(common.revision_pp.loc[common.revision_pp.abs().idxmax()]),
               "limitations": ["Initial-release and latest-vintage values are a revision comparison, not a fully reconstructed vendor information set.",
                               "The series is not joined to exact release timestamps or strategy decision timestamps.",
                               "Revision magnitudes do not establish trading impact or forecast performance.",
                               "FRED/ALFRED coverage and vintage semantics are source-specific."]}
    (OUT / "alfred_pit_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    common.to_csv(OUT / "alfred_pit_revisions.csv", float_format="%.6f")
    selected = common.loc[[pd.Period(q, freq="Q") for q in
                           ("2019Q4", "2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1")]]
    tex = "\\begin{tabular}{lrrr}\\toprule\nQuarter & Initial release & Current vintage & Revision (pp) \\\\\n\\midrule\n"
    for quarter, row in selected.iterrows():
        tex += f"{quarter} & {row.initial:.1f}\\% & {row.latest:.1f}\\% & {row.revision_pp:+.1f} \\\\\n"
    tex += "\\bottomrule\\end{tabular}\n"
    (OUT / "alfred_pit_selected.tex").write_text(tex)

    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    x = common.index.to_timestamp(how="end")
    axes[0].plot(x, common.initial, label="Initial release", color="#0072B2", linewidth=1.5)
    axes[0].plot(x, common.latest, label="Latest vintage", color="#D55E00", linewidth=1.5, alpha=.8)
    axes[0].axhline(0, color="#555555", linewidth=.7)
    axes[0].set_ylabel("Real GDP growth (%, annual rate)")
    axes[0].set_title("A macro observation changes across vintages")
    axes[0].legend(frameon=False, ncol=2)
    axes[0].grid(axis="y", alpha=.25)
    axes[1].bar(x, common.revision_pp, width=65, color="#009E73")
    axes[1].axhline(0, color="#555555", linewidth=.7)
    axes[1].set_ylabel("Latest − initial (pp)")
    axes[1].set_xlabel("Observation quarter")
    axes[1].grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(OUT / "alfred_pit_revisions.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    manifest_path = SNAPSHOT / "manifest.json"
    outputs = ["alfred_pit_metrics.json", "alfred_pit_revisions.csv", "alfred_pit_revisions.pdf",
               "alfred_pit_selected.tex"]
    manifest = {"experiment_id": "C43-ALFRED-PIT-01", "snapshot": str(SNAPSHOT.relative_to(ROOT)),
                "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "outputs": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in outputs}}
    (OUT / "alfred_pit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "limitations"}, indent=2))


if __name__ == "__main__":
    main()
