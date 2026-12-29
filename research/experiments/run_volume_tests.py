"""Run the three volume-wide market studies on data you downloaded.

    python datasets/scripts/get_data.py french
    python research/experiments/run_volume_tests.py 1        (1, 2, 3 or several; 3 takes longest)

The rules are the frozen ones used for the book. Kenneth French revises his files, so your
numbers can differ a little from the recorded results.json, and later months are included.
Results go to datasets/private/volume_tests/; the recorded files are not touched.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SNAPSHOT, OUT = ROOT / "datasets/raw/french-latest", ROOT / "datasets/private/volume_tests"
sys.path.insert(0, str(ROOT / "evoquant/python"))


def load(volume):
    name = "strategies" if volume > 1 else "analysis"
    folder = HERE / f"vol{volume}_market"
    sys.path.insert(0, str(folder))      # worker processes import the module by name
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def main(volume):
    if not (SNAPSHOT / "manifest.json").is_file():
        raise SystemExit("Download the data first: python datasets/scripts/get_data.py french")
    module = load(volume); reader = module if volume == 1 else module.V1
    results = module.evaluate(reader.load(SNAPSHOT))
    recorded = json.loads((HERE / f"vol{volume}_market/results.json").read_text())["results"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"vol{volume}.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nVolume {volume}: main test value, after 10 basis points of cost\n{'test':<12}{'yours':>9}{'book':>9}  verdict (yours / book)")
    for name, row in results.items():
        old = recorded[name]
        print(f"{name:<12}{row['main']['primary']:>9.4f}{old['main']['primary']:>9.4f}  {row.get('verdict')} / {old.get('verdict')}")


if __name__ == "__main__":
    volumes = sys.argv[1:]
    if not volumes or set(volumes) - {"1", "2", "3"}:
        raise SystemExit(__doc__)
    if len(volumes) == 1:
        main(int(volumes[0]))
    else:
        import subprocess
        for v in volumes:                # a fresh process for each, since the studies share module names
            subprocess.run([sys.executable, __file__, v], check=True)
