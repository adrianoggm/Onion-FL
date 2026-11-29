"""Compare Onion-FL and Flower runs of flower_benchmark.py (docs/benchmarks.md).

Pairs the ``benchmark.json`` files under the given folders by experiment,
scenario and seed. Per pair it gives the largest gap over the rounds in
accuracy and macro-F1, the largest weight gap of the final models, and both
frameworks' costs. A pair passes when every round's gap is within the declared
tolerance (0.02). Writes ``comparison.json``:

    python scripts/flower_compare.py runs/benchmark --out results/flower_benchmark
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TOLERANCE = 0.02  # declared in docs/benchmarks.md before the runs
METRICS = ("accuracy", "macro_f1")


def gaps(onion: dict, flower: dict) -> dict[str, float]:
    """The largest |Onion-FL − Flower| over the rounds, per metric."""
    rounds = sorted(set(onion["curve"]) | set(flower["curve"]), key=int)
    missing = [r for r in rounds if r not in onion["curve"] or r not in flower["curve"]]
    if missing:
        raise ValueError(f"rounds {missing} are missing on one side")
    return {
        m: max(abs(onion["curve"][r][m] - flower["curve"][r][m]) for r in rounds)
        for m in METRICS
    }


def pair(folders: list[Path]) -> dict[tuple, dict[str, Path]]:
    pairs: dict[tuple, dict[str, Path]] = {}
    for folder in folders:
        for path in sorted(folder.glob("*/benchmark.json")):
            run = json.loads(path.read_text())
            key = (Path(run["experiment"]).stem, run["scenario"], run["seed"])
            if run["framework"] in pairs.setdefault(key, {}):
                raise ValueError(f"two {run['framework']} runs of {key}")
            pairs[key][run["framework"]] = path.parent
    return pairs


def compare(folders: list[Path]) -> list[dict]:
    rows = []
    for key, sides in sorted(pair(folders).items()):
        if set(sides) != {"onion", "flower"}:
            raise ValueError(f"{key} lacks a side: {sorted(sides)}")
        runs = {
            s: json.loads((p / "benchmark.json").read_text()) for s, p in sides.items()
        }
        models = {s: np.load(p / "model.npz") for s, p in sides.items()}
        weight_gap = max(
            float(np.abs(models["onion"][k] - models["flower"][k]).max())
            for k in models["onion"]
        )
        found = gaps(runs["onion"], runs["flower"])
        last = str(max(int(r) for r in runs["onion"]["curve"]))
        rows.append(
            {
                "experiment": key[0],
                "scenario": key[1],
                "seed": key[2],
                "max_gap": found,
                "passes": all(g <= TOLERANCE for g in found.values()),
                "final": {
                    s: {m: runs[s]["curve"][last][m] for m in METRICS} for s in runs
                },
                "final_weight_gap": weight_gap,
                "cost": {
                    s: {
                        "wall_seconds": runs[s]["wall_seconds"],
                        "messages": runs[s]["messages"],
                        "peak_memory_bytes": runs[s]["peak_memory_bytes"],
                    }
                    for s in runs
                },
                "identity": {
                    s: {
                        k: runs[s].get(k)
                        for k in ("config_id", "code_version", "run_id", "run_hash")
                    }
                    for s in runs
                },
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = compare(args.folders)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"tolerance": TOLERANCE, "pairs": rows}
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    for row in rows:
        gap = row["max_gap"]
        print(
            f"{row['experiment']:<16} {row['scenario'][-28:]:<28} seed {row['seed']} "
            f"acc {gap['accuracy']:.4f} f1 {gap['macro_f1']:.4f} "
            f"w {row['final_weight_gap']:.2e} {'pass' if row['passes'] else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
