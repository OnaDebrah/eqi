"""freeze | acquire | run <snapshot>. Real data needs unchanged, frozen files."""
import hashlib, json, sys, urllib.request
from datetime import datetime, timezone
from pathlib import Path
from analysis import FILES, evaluate, load

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; FREEZE = HERE / "freeze.json"
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FROZEN = [HERE / n for n in ("protocol.md", "analysis.py", "run.py")] + [ROOT / "evoquant/python/evoquant/strategies/momentum.py"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
now = lambda: datetime.now(timezone.utc).isoformat()


def check():
    want = json.loads(FREEZE.read_text())["sha256"]
    bad = [k for k, v in want.items() if sha(ROOT / k) != v]
    if bad:
        raise SystemExit(f"changed since freeze: {bad}")


def main(cmd, *args):
    if cmd == "freeze":
        with FREEZE.open("x") as f:   # never overwrites an earlier freeze
            json.dump({"frozen_at_utc": now(), "sha256": {str(p.relative_to(ROOT)): sha(p) for p in FROZEN}}, f, indent=2)
    elif cmd == "acquire":
        check(); out = ROOT / "datasets/raw" / ("french-vol1-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")); out.mkdir()
        for name in FILES.values():
            with urllib.request.urlopen(BASE + name, timeout=60) as r:
                (out / name).write_bytes(r.read(5_000_000))
        (out / "manifest.json").write_text(json.dumps({"source": BASE, "retrieved_at_utc": now(),
            "sha256": {n: sha(out / n) for n in FILES.values()}}, indent=2))
        print(out)
    elif cmd == "run":
        check(); snap = Path(args[0]); m = json.loads((snap / "manifest.json").read_text())
        if any(sha(snap / n) != h for n, h in m["sha256"].items()):
            raise SystemExit("snapshot does not match its manifest")
        with (HERE / "results.json").open("x") as f:
            json.dump({"run_utc": now(), "data": m, "freeze": json.loads(FREEZE.read_text()), "results": evaluate(load(snap))}, f, indent=2)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
