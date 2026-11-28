from __future__ import annotations

"""Per-run metrics and paired contrasts of the zone governance study (#291).

    python scripts/zone_governance_summary.py runs <runs folder> --out runs.csv
    python scripts/zone_governance_summary.py contrasts runs.csv --out contrasts.json

``runs`` writes one row per finished run of ``experiments/zone_governance.yaml``:
its identity, its arm, the primary metric of the pre-registration
(docs/preregistration/zone_governance.md §4: the macro-F1 of the model each zone
serves, on that zone's test subjects, and their row-weighted ``overall``) and
the secondary ones (accuracy, lost rounds, bytes across the WAN, central ε,
where the attackers sat, clipped updates).

The model a zone serves is the final global model with the zone groups its fog
keeps (``bundle/nodes/<fog>.npz``, ``zone/*``) laid over it. A zone of two fogs
serves two models; its score is their mean. Every model is scored per test
subject and weighted by rows, as ``global/<dataset>`` is: on an arm without
zone groups the score must equal the run's ``global/<dataset>``, and ``runs``
stops if it does not.

``contrasts`` pairs the runs by seed and gives, per sub-study and series, the
pre-registered contrasts (§5) with ``onion_fl.observability.stats``, Holm over
the contrasts of that sub-study and series, and ``seeds_needed`` for the
margin from each ``sd_diff``: the seed rule of §6.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from onion_fl.observability.events import read_events
from onion_fl.observability.stats import (
    holm,
    paired_power,
    paired_test,
    seeds_needed,
    verdict,
)

EXPERIMENT = "zone_governance"
MARGIN = 0.02  # macro-F1, absolute (§4)
ZONES = ("swell", "wesad")
SERIES = (*ZONES, "overall")
# sub-study -> [(contrast id, arm, minus arm, confirmatory)]; §5
CONTRASTS = {
    "sovereignty": [
        ("S1", "four_zone_heads", "flat", True),
        ("S2", "four_zone_adapters_heads", "flat", True),
        ("S0", "four", "flat", False),
    ],
    "attack": [
        ("A1", "four_wesad_clip_attack", "flat_clip_attack", True),
        ("A2", "four_wesad_clip", "flat_clip", True),
        ("A3", "four_attack", "four", False),
        ("A4", "flat_attack", "flat", False),
        ("A5", "four_wesad_clip_attack", "four_attack", False),
        ("A6", "flat_clip_attack", "flat_attack", False),
        # amendment (§10): the same defence at every fog
        ("A7", "four_all_clip_attack", "flat_clip_attack", False),
        ("A8", "four_wesad_clip_attack", "four_all_clip_attack", False),
    ],
    "privacy": [
        ("P1", "four_wesad_dp", "flat_dp", True),
        ("P2", "four_wesad_dp", "four", False),
        ("P3", "flat_dp", "flat", False),
        # amendment (§10): DP at every fog
        ("P4", "four_all_dp", "flat_dp", False),
        ("P5", "four_wesad_dp", "four_all_dp", False),
    ],
}


def arm(config: dict) -> str:
    """The arm of a run's config: topology, kept groups, attack."""
    topology = config["topology"]["name"].removeprefix("zg_")
    name = topology.replace("four_fogs", "four")
    sharing = config["learning"].get("sharing", "fedavg")
    sharing = sharing if isinstance(sharing, str) else sharing["name"]
    name += {
        "fedavg": "",
        "zone": "_zone_heads",
        "custom": "_zone_adapters_heads",
    }[sharing]
    return name + ("_attack" if config.get("attack") else "")


def zone_of(node: str, fogs: dict[str, str]) -> str:
    """'swell', 'wesad' or 'dc': the side of the WAN a node is on. A fog is
    in its home dataset's zone; an edge or a validation evaluator in its
    dataset's; the cloud, a flat aggregator and the test evaluators in 'dc'."""
    if node in fogs:
        return fogs[node] or "dc"
    parts = node.split("-")
    if parts[0] in ZONES:
        return parts[0]
    if parts[0] == "val" and len(parts) > 1 and parts[1] in ZONES:
        return parts[1]
    return "dc"


def fog_homes(config: dict) -> dict[str, str | None]:
    return {n["id"]: n.get("home") for n in config["topology"]["fog"]["nodes"]}


def overall(scores: dict[str, float], rows: dict[str, int]) -> float:
    """Every test subject scored by its zone's model, weighted by rows."""
    return sum(scores[z] * rows[z] for z in ZONES) / sum(rows[z] for z in ZONES)


_SPLITS: dict[str, tuple] = {}


def _split(meta: dict):
    """The run's split, rebuilt from its own config (one per data identity)."""
    from onion_fl.experiment.config import parse_experiment
    from onion_fl.experiment.runner import _scenario_data
    from onion_fl.experiment.sweep import Scenario

    key = meta.get("data_id") or meta["config_id"]
    if key not in _SPLITS:
        config = parse_experiment(meta["config"], signed=True)
        scenario = Scenario(meta["scenario"], meta["seed"], config, meta["config_id"])
        _, split, _, _ = _scenario_data(scenario, parent=None)
        _SPLITS[key] = (config, split)
    return _SPLITS[key]


def zone_scores(path: Path, meta: dict) -> tuple[dict, dict, dict]:
    """Per zone, the macro-F1 and accuracy of the model(s) it serves on its
    test subjects, and its test rows."""
    from onion_fl.learning.metrics import compute, predict
    from onion_fl.learning.model import load_arrays, models
    from onion_fl.roles.policies import create

    config, split = _split(meta)
    with np.load(path / "model.npz") as npz:
        global_state = {k: npz[k] for k in npz.files}
    homes = fog_homes(meta["config"])
    f1, acc, rows = {}, {}, {}
    for zone in ZONES:
        fogs = [f for f, home in homes.items() if home in (zone, None)]
        subjects = [s for s in split.test if s.dataset == zone]
        rows[zone] = sum(len(s.y) for s in subjects)
        per_fog = []
        for fog in sorted(fogs):
            state = dict(global_state)
            with np.load(path / "bundle" / "nodes" / f"{fog}.npz") as npz:
                state |= {
                    k.removeprefix("zone/"): npz[k]
                    for k in npz.files
                    if k.startswith("zone/")
                }
            model = create(models, config.learning.model).build(
                [subjects[0].shape], seed=meta["seed"]
            )
            load_arrays(model, state)
            totals = defaultdict(float)
            for s in subjects:
                y = np.asarray(s.y, np.int64)
                values = compute(
                    predict(model, s.X), y, s.n_classes, ["macro_f1", "accuracy"]
                )
                for name, value in values.items():
                    totals[name] += value * len(y)
            per_fog.append({k: v / rows[zone] for k, v in totals.items()})
        f1[zone] = float(np.mean([p["macro_f1"] for p in per_fog]))
        acc[zone] = float(np.mean([p["accuracy"] for p in per_fog]))
    return f1, acc, rows


def metrics(path: Path) -> dict:
    meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    events = read_events(path / "events.jsonl")
    config = meta["config"]
    name = arm(config)
    homes = fog_homes(config)
    root = config["topology"]["root"]["id"]
    wan, lost, failed, clipped = 0.0, 0, 0, 0
    epsilon: dict[str, float] = {}
    parent: dict[str, str] = {}
    attackers: list[str] = []
    for e in events:
        tags = e.get("tags") or {}
        if e["name"] == "message.sent" and tags.get("dst") is not None:
            parent.setdefault(e["node"], tags["dst"])
            if zone_of(e["node"], homes) != zone_of(tags["dst"], homes):
                wan += e["value"] or 0.0
        elif e["name"] == "round.quorum_failed":
            failed += 1
            lost += e["node"] == root
        elif e["name"] == "diagnostic.privacy_epsilon":
            epsilon[e["node"]] = e["value"]
        elif e["name"] == "diagnostic.clipped":
            clipped += int(e["value"] or 0)
        elif e["name"] == "data.attack":
            attackers = list(tags.get("edges") or [])
    f1, acc, rows = zone_scores(path, meta)
    keeps_zone_groups = name.startswith("four_zone")
    last = summary["final"].get("global/*", {}).get("round")
    stale = 0
    for zone in ZONES:  # the check of the module docstring
        final = summary["final"].get(f"global/{zone}", {})
        reported = final.get("macro_f1")
        if final.get("round") != last:
            # the dataset's last global evaluation predates the final model
            # (rounds lost under attack): only the rescored model is final
            stale += 1
            continue
        if not keeps_zone_groups and not math.isclose(f1[zone], reported, abs_tol=1e-9):
            raise SystemExit(f"{path}: {zone} rescored {f1[zone]}, run has {reported}")
    by_fog = defaultdict(int)
    for edge in attackers:
        by_fog[parent.get(edge, "?")] += 1
    code = meta.get("code_version") or {}
    return {
        "run_id": meta["run_id"],
        "arm": name,
        "seed": meta["seed"],
        **{f"{z}_macro_f1": f1[z] for z in ZONES},
        "overall_macro_f1": overall(f1, rows),
        **{f"{z}_accuracy": acc[z] for z in ZONES},
        "overall_accuracy": overall(acc, rows),
        **{f"{z}_rows": rows[z] for z in ZONES},
        "root_lost_rounds": lost,
        "quorum_failed_all": failed,
        "wan_bytes": wan,
        "epsilon": max(epsilon.values()) if epsilon else None,
        "attackers": ";".join(sorted(attackers)),
        "attackers_by_fog": ";".join(f"{f}:{n}" for f, n in sorted(by_fog.items())),
        "clipped": clipped,
        "stale_global_eval": stale,
        "wall_seconds": summary.get("wall_seconds"),
        "topology_id": meta["topology_id"],
        "config_id": meta["config_id"],
        "data_id": meta.get("data_id"),
        "run_hash": meta["run_hash"],
        "commit": code.get("commit"),
        "dirty": code.get("dirty"),
    }


def _test(d: np.ndarray, margin: float) -> dict:
    out = paired_test(d, margin)
    return {
        k: (None if isinstance(v, float) and math.isnan(v) else v)
        for k, v in out.items()
    }


def contrasts(rows: list[dict], margin: float = MARGIN) -> list[dict]:
    table: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for row in rows:
        for series in SERIES:
            raw = row.get(f"{series}_macro_f1")
            if raw not in (None, ""):
                table[(row["arm"], series)][int(row["seed"])] = float(raw)
    out = []
    for study, planned in CONTRASTS.items():
        for series in SERIES:
            family = []
            for cid, a, b, confirmatory in planned:
                x, y = table[(a, series)], table[(b, series)]
                seeds = sorted(x.keys() & y.keys())
                if len(seeds) < 2:
                    continue
                d = np.array([x[s] - y[s] for s in seeds])
                stats = _test(d, margin)
                sd = stats["sd_diff"]
                stats["seeds_needed"] = (
                    None
                    if sd is None
                    else 2
                    if sd < 1e-12  # no spread but float noise
                    else seeds_needed(margin, sd)
                )
                family.append(
                    {
                        "study": study,
                        "series": series,
                        "id": cid,
                        "contrast": f"{a} - {b}",
                        "confirmatory": confirmatory,
                        "margin": margin,
                        **stats,
                    }
                )
            adjusted = holm(
                [np.nan if f["p_perm"] is None else f["p_perm"] for f in family]
            )
            for f, p in zip(family, adjusted, strict=True):
                f["p_adj"] = None if math.isnan(p) else p
                f["verdict"] = verdict(
                    1.0 if f["p_adj"] is None else f["p_adj"],
                    1.0 if f["p_tost"] is None else f["p_tost"],
                )
            out += family
    return out


def seed_rule(rows: list[dict], low: int = 10, high: int = 30) -> dict:
    """§6: the largest seeds_needed over the confirmatory contrasts, clamped,
    and the confirmatory contrasts underpowered at that n."""
    confirmatory = [c for c in rows if c["confirmatory"]]
    needed = [
        (c["seeds_needed"], c["study"], c["series"], c["id"])
        for c in confirmatory
        if c["seeds_needed"] is not None
    ]
    worst = max(needed) if needed else (None, None, None, None)
    n = min(max(worst[0] or low, low), high)
    under = [
        {
            "study": c["study"],
            "series": c["series"],
            "id": c["id"],
            "sd_diff": c["sd_diff"],
            "power": paired_power(n, c["margin"], c["sd_diff"]),
        }
        for c in confirmatory
        if c["sd_diff"] and paired_power(n, c["margin"], c["sd_diff"]) < 0.8
    ]
    return {"largest": worst[0], "at": worst[1:], "n": n, "underpowered": under}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    runs = sub.add_parser("runs")
    runs.add_argument("folder")
    runs.add_argument("--out", required=True)
    pairs = sub.add_parser("contrasts")
    pairs.add_argument("csv")
    pairs.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "runs":
        out = []
        for run_json in sorted(Path(args.folder).glob("*/run.json")):
            meta = json.loads(run_json.read_text(encoding="utf-8"))
            if meta["config"].get("name") != EXPERIMENT:
                continue
            if meta.get("status") != "finished":
                print(f"{run_json.parent.name}: {meta.get('status')}, left out")
                continue
            out.append(metrics(run_json.parent))
        out.sort(key=lambda r: (r["arm"], r["seed"]))
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
        print(f"{len(out)} runs -> {args.out}")
        return
    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result = contrasts(rows)
    report = {"contrasts": result, "seed_rule": seed_rule(result)}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["seed_rule"], indent=2))


if __name__ == "__main__":
    main()
