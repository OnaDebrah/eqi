"""Bounded LLM-versus-random expression search on cached monthly ETF returns."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T152702Z"
OUT = Path(__file__).resolve().parent / "market"
PROPOSALS = Path(__file__).resolve().parent / "llm_candidates.json"
FILES = {"SPY": "01_yahoo_finance_yfinance_SPY.json", "QQQ": "02_yahoo_finance_yfinance_QQQ.json", "IWM": "03_yahoo_finance_yfinance_IWM.json", "EFA": "04_yahoo_finance_yfinance_EFA.json", "EEM": "05_yahoo_finance_yfinance_EEM.json", "TLT": "06_yahoo_finance_yfinance_TLT.json", "IEF": "07_yahoo_finance_yfinance_IEF.json", "LQD": "08_yahoo_finance_yfinance_LQD.json", "GLD": "09_yahoo_finance_yfinance_GLD.json", "VNQ": "10_yahoo_finance_yfinance_VNQ.json", "DBC": "11_yahoo_finance_yfinance_DBC.json"}
FEATURES = ("mom_1m", "mom_3m", "mom_6m", "mom_12m", "vol_6m", "reversal_1m")
TRAIN_END = pd.Timestamp("2015-12-31")
VAL_START, VAL_END = pd.Timestamp("2016-01-01"), pd.Timestamp("2019-12-31")
TEST_START = pd.Timestamp("2020-01-01")
N_PROPOSALS, COST, RANDOM_SEED = 24, 0.001, 630063


def read_env():
    env = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1); env[k.strip()] = v.strip().strip("'\"")
    env.update(os.environ)
    return env


def propose():
    key = read_env().get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY is not configured in .env or environment")
    grammar = {"features": list(FEATURES), "operators": ["rank(expr)", "-expr", "expr + expr", "expr - expr"], "max_depth": 3, "constraints": ["Use only the named features and operators.", "Do not use constants, look-ahead data, external functions, code, or market performance claims.", "Return 24 distinct expressions as formula strings; no descriptions or prose."]}
    payload = {"model": "deepseek-flash", "temperature": 0.7, "max_tokens": 2400, "response_format": {"type": "json_object"}, "messages": [
        {"role": "system", "content": "You propose candidate cross-sectional monthly ranking signals. Return JSON exactly as {\"candidates\":[{\"formula\":\"...\"}]}. Follow the supplied grammar. Expressions are proposals only; they will be parsed and evaluated in a separate locked evaluator."},
        {"role": "user", "content": json.dumps(grammar)},
    ]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "llm_proposal_request.json").write_text(json.dumps({"request": payload, "feature_contract": "Features use monthly adjusted-close returns/volatility computed through the decision month-end only.", "candidate_budget": N_PROPOSALS}, indent=2) + "\n")
    req = Request("https://api.deepseek.com/chat/completions", data=json.dumps(payload).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urlopen(req, timeout=90) as response:
            result = json.loads(response.read())
    except HTTPError as exc:
        raise RuntimeError(f"DeepSeek proposal request failed: HTTP {exc.code}: {exc.read().decode('utf-8','replace')[:250]}") from None
    except URLError as exc:
        raise RuntimeError(f"DeepSeek proposal request failed: {exc.reason}") from None
    content = result["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    record = {"provider": "DeepSeek API", "model": result.get("model", payload["model"]), "usage": result.get("usage", {}), "candidates": parsed.get("candidates", []), "response_id": result.get("id")}
    PROPOSALS.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"saved": str(PROPOSALS.relative_to(ROOT)), "model": record["model"], "candidates_returned": len(record["candidates"]), "usage": record["usage"]}, indent=2))


def parse_formula(text):
    tree = ast.parse(text, mode="eval")
    def check(n, depth=0):
        if depth > 3: raise ValueError("expression too deep")
        if isinstance(n, ast.Name) and n.id in FEATURES: return
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "rank" and len(n.args) == 1 and not n.keywords:
            check(n.args[0], depth + 1); return
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): check(n.operand, depth + 1); return
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
            check(n.left, depth + 1); check(n.right, depth + 1); return
        raise ValueError("unsupported node or operator")
    check(tree.body)
    return ast.unparse(tree.body)


def load_panel():
    closes = {}
    for symbol, filename in FILES.items():
        raw = json.loads((SNAPSHOT / filename).read_text())["payload"]["bars"]
        frame = pd.DataFrame(raw)
        ix = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        s = pd.Series(pd.to_numeric(frame["Adj Close"], errors="coerce").to_numpy(), index=ix).dropna()
        closes[symbol] = s[~s.index.duplicated(keep="last")].sort_index()
    daily = pd.concat(closes, axis=1, join="inner").dropna()
    monthly = daily.resample("ME").last().dropna()
    ret = monthly.pct_change()
    feature = {"mom_1m": ret, "mom_3m": monthly.pct_change(3), "mom_6m": monthly.pct_change(6), "mom_12m": monthly.pct_change(12), "vol_6m": ret.rolling(6).std(), "reversal_1m": -ret}
    features = {k: v for k, v in feature.items()}
    y = ret.shift(-1)
    dates = monthly.index
    valid = np.array([all(np.isfinite(features[k].loc[d].to_numpy()).all() for k in FEATURES) and np.isfinite(y.loc[d].to_numpy()).all() for d in dates])
    return monthly, features, y, dates[valid]


def eval_node(node, features, date):
    if isinstance(node, ast.Name): return features[node.id].loc[date].to_numpy(dtype=float)
    if isinstance(node, ast.Call) and node.func.id == "rank":
        values = eval_node(node.args[0], features, date)
        ranks = pd.Series(values).rank(method="average", pct=True).to_numpy()
        return ranks - ranks.mean()
    if isinstance(node, ast.UnaryOp): return -eval_node(node.operand, features, date)
    left, right = eval_node(node.left, features, date), eval_node(node.right, features, date)
    return left + right if isinstance(node.op, ast.Add) else left - right


def mean_rank_ic(formula, features, target, dates):
    node = ast.parse(formula, mode="eval").body
    vals = []
    for d in dates:
        score = eval_node(node, features, d); actual = target.loc[d].to_numpy(dtype=float)
        if np.std(score) == 0 or np.std(actual) == 0: continue
        vals.append(float(np.corrcoef(pd.Series(score).rank().to_numpy(), pd.Series(actual).rank().to_numpy())[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


def random_formulas(n, seed):
    rng = random.Random(seed); pool = {f"rank({name})" for name in FEATURES}
    bases = sorted(pool)
    for a in bases:
        pool.add(f"-({a})")
    for _ in range(500):
        a, b = rng.sample(bases, 2); op = rng.choice(("+", "-")); pool.add(f"({a}) {op} ({b})")
    items = sorted(pool); rng.shuffle(items)
    if len(items) < n:
        raise ValueError(f"random grammar produced only {len(items)} candidates; need {n}")
    return items[:n]


def targets(formula, features, dates):
    node = ast.parse(formula, mode="eval").body
    out = {}
    for d in dates:
        score = eval_node(node, features, d)
        order = np.argsort(-score, kind="stable")
        weights = np.zeros(len(FILES)); weights[order[:3]] = 1 / 3
        out[d] = weights
    return out


def evaluate_portfolio(name, formula, dates, features, target_returns):
    if formula == "equal_weight":
        desired = {d: np.ones(len(FILES)) / len(FILES) for d in dates}
    else:
        desired = targets(formula, features, dates)
    nav = 1.0; weights = np.zeros(len(FILES)); wealth = [1.0]; turnovers = []
    for d in dates:
        target = desired[d]
        turnover = float(np.abs(target - weights).sum()); turnovers.append(turnover)
        nav *= max(1e-12, 1 - COST * turnover)
        r = target_returns.loc[d].to_numpy(dtype=float)
        gross = float(np.dot(target, r)); nav *= 1 + gross
        denom = max(1e-12, 1 + gross)
        weights = target * (1 + r) / denom
        wealth.append(nav)
    if weights.sum() > 0:
        nav *= max(1e-12, 1 - COST * float(weights.sum())); wealth[-1] = nav
    wealth = np.asarray(wealth); daily = np.diff(wealth) / wealth[:-1]
    years = len(daily) / 12
    vol = float(np.std(daily, ddof=1) * np.sqrt(12)) if len(daily) > 1 else 0.0
    sharpe = float(np.mean(daily) / np.std(daily, ddof=1) * np.sqrt(12)) if len(daily) > 1 and np.std(daily, ddof=1) else 0.0
    dd = wealth / np.maximum.accumulate(wealth) - 1
    return {"wealth": wealth, "metrics": {"cumulative_net_return": float(wealth[-1] - 1), "annualized_geometric_return": float(wealth[-1] ** (1 / years) - 1), "annualized_volatility": vol, "sharpe_rf_zero": sharpe, "max_drawdown": float(dd.min()), "mean_turnover_l1": float(np.mean(turnovers))}}


def main():
    if "--propose" in sys.argv:
        propose(); return
    if not PROPOSALS.exists():
        raise SystemExit(f"No archived LLM candidates at {PROPOSALS}; first run this script with --propose")
    proposal_doc = json.loads(PROPOSALS.read_text())
    raw_candidates = [x.get("formula", "") for x in proposal_doc["candidates"] if isinstance(x, dict)]
    valid, rejected = [], []
    for formula in raw_candidates:
        try:
            canonical = parse_formula(formula)
            if canonical not in valid: valid.append(canonical)
        except Exception as exc:
            rejected.append({"formula": formula, "reason": str(exc)})
    if not valid: raise SystemExit("LLM returned no valid unique formulas")
    monthly, features, future, dates = load_panel()
    train_dates = dates[dates <= TRAIN_END]
    val_dates = dates[(dates >= VAL_START) & (dates <= VAL_END)]
    test_dates = dates[dates >= TEST_START]
    random_candidates = random_formulas(len(valid), RANDOM_SEED)
    manual = "rank(mom_12m)"
    scores = {"LLM proposed": {f: mean_rank_ic(f, features, future, train_dates) for f in valid}, "Random proposer": {f: mean_rank_ic(f, features, future, train_dates) for f in random_candidates}}
    selected = {name: max(items, key=items.get) for name, items in scores.items()}
    selected["Fixed 12-month momentum"] = parse_formula(manual)
    names = list(selected)
    summaries = {"training": {}, "validation": {}, "holdout": {}}
    returns = {}
    for period, pdates in (("validation", val_dates), ("holdout", test_dates)):
        returns[period] = {}
        for name, formula in selected.items():
            res = evaluate_portfolio(name, formula, pdates, features, future)
            returns[period][name] = res
            summaries[period][name] = res["metrics"]
    for name in names:
        summaries["training"][name] = {"selected_formula": selected[name], "candidate_count": len(valid) if name == "LLM proposed" else len(random_candidates) if name == "Random proposer" else 1, "mean_rank_ic": mean_rank_ic(selected[name], features, future, train_dates)}
    # Validation is diagnostic only; candidates and portfolio rules remain frozen.
    OUT.mkdir(parents=True, exist_ok=True)
    table = [r"\begin{tabular}{lrrrr}", r"\toprule", "Method & Cumulative & Annualized & Sharpe & Max DD " + r"\\", r"\midrule"]
    for name in names:
        m = summaries["holdout"][name]
        table.append(f"{name} & {m['cumulative_net_return']:.3f} & {m['annualized_geometric_return']:.3f} & {m['sharpe_rf_zero']:.2f} & {m['max_drawdown']:.3f} " + r"\\")
    table += [r"\bottomrule\end{tabular}"]
    (OUT / "market_results_table.tex").write_text("\n".join(table) + "\n")
    fig, ax = plt.subplots(figsize=(7.1, 4.0)); colors = {"LLM proposed": "#CC79A7", "Random proposer": "#009E73", "Fixed 12-month momentum": "#D55E00"}
    xdates = np.r_[test_dates[0], test_dates]
    for name in names: ax.plot(xdates, returns["holdout"][name]["wealth"], label=name, lw=1.15, color=colors[name])
    ax.set(title="Expression search on ETF returns: locked 2020–2026 holdout", xlabel="Decision month", ylabel="Growth of $1 net of stylized costs")
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y")); ax.grid(alpha=.22); ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(OUT / "market_wealth.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)
    actual_last = max(pd.to_datetime(json.loads((SNAPSHOT / f).read_text())["payload"]["bars"][-1]["t"]).date() for f in FILES.values())
    metrics = {"experiment_id": "C63-MKT-SEARCH-01", "status": "exploratory_chronological_historical_ETF_expression_search", "data_snapshot": "market-pilot-20261212T152702Z", "assets": list(FILES), "common_price_start": str(monthly.index[0].date()), "common_price_end_month_label": str(monthly.index[-1].date()), "latest_raw_observation_date": str(actual_last), "feature_origin_start": str(dates[0].date()), "training_end": str(train_dates[-1].date()), "validation_period": [str(val_dates[0].date()), str(val_dates[-1].date())], "holdout_period": [str(test_dates[0].date()), str(test_dates[-1].date())], "monthly_eligible_origins": int(len(dates)), "cost_per_l1_turnover": COST, "target_rule": "Each month select the top three of eleven ETFs by formula score, equal-weight them, and hold through the next month; equal-weight all 11 for the reference baseline.", "fitness": "Training-period mean monthly cross-sectional Spearman rank IC between candidate score and next-month adjusted return.", "proposal_protocol": {"llm_model": proposal_doc.get("model"), "llm_returned": len(raw_candidates), "llm_valid_unique": len(valid), "llm_rejected_or_duplicate": len(raw_candidates) - len(valid), "llm_rejections": rejected, "random_candidates": len(random_candidates), "seed": RANDOM_SEED, "no_feedback": "LLM received only feature definitions and operator grammar, not market observations or evaluation scores."}, "selected_formulas": selected, "training_selection_metrics": summaries["training"], "validation_metrics": summaries["validation"], "holdout_metrics": summaries["holdout"], "limitations": ["Eleven current ETF products form a survivor and product-history sample; this is not a point-in-time investable universe.", "Expressions are a small allowlisted grammar; LLM proposal quality is not representative of a full agent search system.", "Only one LLM proposal call and one market history are used; no independent-market uncertainty or confirmatory replication is available.", "10 bp per unit L1 turnover is a stylized cost, not measured execution; no market impact, tax, financing or capacity model.", "Adjusted closing prices are retrospective; decisions and fills are idealized at monthly closes.", "The result is descriptive and is not evidence that LLM-generated alpha generalizes or is investable."]}
    (OUT / "market_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    input_files = [SNAPSHOT / f for f in FILES.values()] + [PROPOSALS, Path(__file__)]
    manifest = {"experiment_id": metrics["experiment_id"], "inputs": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files}, "outputs": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in ("market_metrics.json", "market_results_table.tex", "market_wealth.pdf")}}
    (OUT / "market_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"proposal_protocol": metrics["proposal_protocol"], "selected_formulas": selected, "training": summaries["training"], "validation": summaries["validation"], "holdout": summaries["holdout"]}, indent=2))


if __name__ == "__main__": main()
