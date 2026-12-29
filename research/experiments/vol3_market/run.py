"""freeze | run. Real data needs unchanged, frozen files."""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; FREEZE = HERE / "freeze.json"
SNAP = ROOT / "datasets/raw/french-vol1-20261228T042314Z"; LIB = ROOT / "evoquant/python/evoquant"
FROZEN = [HERE / n for n in ("protocol.md", "strategies.py", "run.py")] + [HERE.parent / "vol1_market/analysis.py", HERE.parent / "vol2_market/strategies.py", HERE.parent / "ch72/run_autonomy_benchmark.py", SNAP / "manifest.json"] + \
    [LIB / n for n in ("nn/baseline.py", "ml/trees.py", "portfolio/multiperiod.py", "strategies/hrp.py", "strategies/momentum.py", "strategies/regimes.py",
                       "strategies/risk_parity.py", "strategies/robust.py")]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
now = lambda: datetime.now(timezone.utc).isoformat()


def main(cmd):
    if cmd == "freeze":
        with FREEZE.open("x") as f:   # never overwrites an earlier freeze
            json.dump({"frozen_at_utc": now(), "sha256": {str(p.relative_to(ROOT)): sha(p) for p in FROZEN}}, f, indent=2)
    elif cmd == "run":
        want = json.loads(FREEZE.read_text()); bad = [k for k, v in want["sha256"].items() if sha(ROOT / k) != v]
        if bad:
            raise SystemExit(f"changed since freeze: {bad}")
        m = json.loads((SNAP / "manifest.json").read_text())
        if any(sha(SNAP / n) != h for n, h in m["sha256"].items()):
            raise SystemExit("snapshot does not match its manifest")
        from strategies import V1, evaluate
        with (HERE / "results.json").open("x") as f:
            json.dump({"run_utc": now(), "data": m, "freeze": want, "results": evaluate(V1.load(SNAP))}, f, indent=2)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
