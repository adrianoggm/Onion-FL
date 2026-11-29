"""Run one scenario's flat FedAvg on Onion-FL or on Flower, for docs/benchmarks.md.

Issue #248. ``--framework onion`` runs the scenario as ``onion_fl run`` does
(``run_scenario``, in this process). ``--framework flower`` runs it with
Flower's own round loop. Flower's ``FedAvg``
strategy (``flwr.serverapp.strategy``) runs its ``start`` loop: it samples the
nodes, sends each the global ``ArrayRecord``, aggregates the replies weighted
by ``num-examples`` and evaluates centrally after every round. Each node is a
Flower ``ClientApp``. What Flower does not give here is its simulation engine,
which needs Ray (not available for this setup): an in-memory ``Grid`` hands
each message to the node's ``ClientApp`` in this process, one after another.

Everything else comes from Onion-FL, so that only the federation framework
changes (``docs/benchmarks.md``):

- the clients, their data and the test subjects (``_scenario_data``,
  ``edge_specs``: the same partition, preprocessing and placement);
- the initial state of the run's seed;
- the local update: the experiment's trainer on each client's model, with
  that edge's RNG stream ``node_rng(seed, edge_id)``;
- the metrics: each test subject scored, then ``reduce_reports``.

It writes ``benchmark.json`` (identity, per-round metrics, wall time, bytes
and peak memory) and the final ``model.npz`` to ``--out``:

    python scripts/flower_benchmark.py experiments/cifar10_cnn_aug.yaml \\
        --scenario "data.datasets.cifar10.options.partition=iid" --seed 0 \\
        --framework flower --out runs/benchmark/cifar10_iid_flower_0
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import flwr
import numpy as np
from flwr.app import (
    Array,
    ArrayRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp
from flwr.common.serde import message_to_proto
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg
from flwr.supercore.task_identity import TaskIdentity

from onion_fl.core.context import node_rng
from onion_fl.experiment.config import load_experiment
from onion_fl.experiment.runner import _scenario_data, edge_specs, run_scenario
from onion_fl.experiment.sweep import scenarios
from onion_fl.learning.metrics import evaluate, reduce_reports
from onion_fl.learning.model import load_arrays, state_arrays


class LocalGrid(Grid):
    """Delivers each message to its node's ``ClientApp`` in this process."""

    def __init__(self, apps: dict[int, tuple[ClientApp, Context]]) -> None:
        self.apps, self.bytes, self.messages = apps, 0, 0
        self._run = None

    def set_run(self, run) -> None:
        self._run = run

    @property
    def run(self):
        return self._run

    def create_message(self, content, message_type, dst_node_id, group_id, ttl=None):
        return Message(content, dst_node_id, message_type, ttl=ttl, group_id=group_id)

    def get_node_ids(self) -> Iterable[int]:
        return list(self.apps)

    def push_messages(self, messages):
        raise NotImplementedError("send_and_receive only")

    def pull_messages(self, message_ids):
        raise NotImplementedError("send_and_receive only")

    def _size(self, message: Message) -> int:
        return message_to_proto(message).ByteSize()

    def send_and_receive(self, messages, *, timeout=None):
        replies = []
        for message in messages:
            app, context = self.apps[message.metadata.dst_node_id]
            reply = app(message, context)
            self.bytes += self._size(message) + self._size(reply)
            self.messages += 2
            replies.append(reply)
        return replies


class FedAvg64(FedAvg):
    """Flower's FedAvg with only the sum of its aggregation in float64.

    A diagnostic (docs/benchmarks.md): ``aggregate_arrayrecords`` sums the
    weighted arrays in float32, in reply order; this computes Onion-FL's
    ``fedavg`` instead, in float64 by client and cast back. Sampling, weights
    and the round loop stay Flower's.
    """

    def aggregate_train(self, server_round, replies):
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid:
            return None, None
        # Onion-FL's order and formula: by client, sum(w * x) / sum(w).
        valid = sorted(valid, key=lambda m: m.metadata.src_node_id)
        contents = [m.content for m in valid]
        weights = np.array(
            [
                float(next(iter(c.metric_records.values()))[self.weighted_by_key])
                for c in contents
            ]
        )
        records = [next(iter(c.array_records.values())) for c in contents]
        arrays = {}
        for key in records[0]:
            values = [r[key].numpy() for r in records]
            stacked = np.stack([v.astype(np.float64) for v in values])
            shape = (-1,) + (1,) * (stacked.ndim - 1)
            mean = (stacked * weights.reshape(shape)).sum(axis=0) / weights.sum()
            arrays[key] = Array(mean.astype(values[0].dtype))
        return ArrayRecord(arrays), self.train_metrics_aggr_fn(
            contents, self.weighted_by_key
        )


def client_app(spec, trainer_rng: np.random.Generator) -> ClientApp:
    """A Flower ClientApp around one Onion-FL edge's model, data and trainer."""
    app = ClientApp()

    @app.train()
    def train(msg: Message, context: Context) -> Message:
        received = msg.content["arrays"].to_numpy_ndarrays()
        received = dict(zip(state_arrays(spec.model), received, strict=True))
        load_arrays(spec.model, received)
        result = spec.trainer.train(
            spec.model, spec.data, received=received, ctx=_Ctx(trainer_rng)
        )
        content = RecordDict(
            {
                "arrays": ArrayRecord(list(state_arrays(spec.model).values())),
                "metrics": MetricRecord(
                    {"num-examples": result.examples, "train_loss": result.loss}
                ),
            }
        )
        return Message(content, reply_to=msg)

    return app


class _Ctx:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng


def _peak_memory_bytes() -> int | None:
    """Peak working set of this process (Windows), or max RSS elsewhere."""
    if sys.platform == "win32":

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p  # a 64-bit handle
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Counters),
            ctypes.c_ulong,
        ]
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _commit() -> dict:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=60
    ).stdout.strip()
    return {"commit": head or "unknown", "dirty": bool(dirty)}


def _scenario(path: str, name: str | None, seed: int):
    config = load_experiment(path)
    chosen = [
        s
        for s in scenarios(config)
        if s.seed == seed and (name is None or s.name == name)
    ]
    if len(chosen) != 1:
        names = sorted({s.name for s in scenarios(config)})
        raise SystemExit(f"pick one scenario with --scenario, among {names}")
    return chosen[0]


def run_onion(scenario) -> tuple[dict, dict, dict]:
    """``onion_fl run`` of the scenario: global curve, final model and run facts."""
    folder = run_scenario(scenario)
    curve: dict[int, dict[str, float]] = {}
    with open(folder / "events.jsonl", encoding="utf-8") as events:
        for line in events:
            if '"kind":"metric"' not in line or '"role":"coordinator"' not in line:
                continue
            event = json.loads(line)
            name = event["name"]
            if event["tags"].get("model") == "global" and name.startswith("eval."):
                if not name.startswith("eval.confusion"):
                    curve.setdefault(event["round"], {})[name[5:]] = event["value"]
    summary = json.loads((folder / "summary.json").read_text())
    run = json.loads((folder / "run.json").read_text())
    final = dict(np.load(folder / "model.npz"))
    facts = {
        "run_id": run["run_id"],
        "run_hash": run["run_hash"],
        "data": run["data_id"],
        "wall_seconds": summary["wall_seconds"],
        "messages": {k: summary["messages"][k] for k in ("sent", "bytes")},
    }
    return curve, final, facts


def run_flower(scenario, aggregate: str = "float32") -> tuple[dict, dict, dict]:
    """The scenario under Flower's FedAvg loop: global curve, final model, facts."""
    config = scenario.config
    topology, split, placement, digests = _scenario_data(scenario)
    edges, initial = edge_specs(scenario, topology, split, placement)
    specs = [s for group in edges.values() for s in group]
    trainers = sorted((s for s in specs if s.train), key=lambda s: s.id)
    tests = sorted((s for s in specs if not s.train), key=lambda s: s.id)
    leaves = {leaf for leaf, group in edges.items() if any(s.train for s in group)}
    if len(leaves) != 1 or any(s.attack or s.privacy or s.stream for s in trainers):
        raise SystemExit("flower_benchmark compares plain flat FedAvg only")
    metrics = list(config.evaluation.metrics)

    apps = {}
    for number, spec in enumerate(trainers, start=1):
        context = Context(
            run_id=0, node_id=number, node_config={}, state=RecordDict(), run_config={}
        )
        apps[number] = (client_app(spec, node_rng(scenario.seed, spec.id)), context)
    grid = LocalGrid(apps)
    keys = list(initial)
    curve: dict[int, dict[str, float]] = {}

    def central(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        state = dict(zip(keys, arrays.to_numpy_ndarrays(), strict=True))
        reports = []
        for spec in tests:
            load_arrays(spec.model, state)
            reports.append(evaluate(spec.model, spec.data, metrics))
        scores, _ = reduce_reports(reports)
        keep = {k: float(v) for k, v in scores.items() if not k.startswith("confusion")}
        if server_round:  # round 0 is the initial model; Onion-FL starts at 1
            curve[server_round] = keep
        return MetricRecord({k: v for k, v in keep.items() if "." not in k})

    # What a SuperLink would stamp on each message: one run, sent by the server.
    TaskIdentity.run_id, TaskIdentity.node_id, TaskIdentity.task_id = 0, 0, 0
    random.seed(scenario.seed)  # Flower samples nodes with Python's random
    strategy = (FedAvg if aggregate == "float32" else FedAvg64)(
        fraction_train=1.0,
        fraction_evaluate=0.0,
        min_train_nodes=len(trainers),
        min_available_nodes=len(trainers),
    )
    start = time.perf_counter()
    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord([np.asarray(initial[k]) for k in keys]),
        num_rounds=config.rounds,
        evaluate_fn=central,
    )
    facts = {
        "flwr": flwr.__version__,
        "aggregate": aggregate,
        "data": digests,
        "wall_seconds": time.perf_counter() - start,
        "messages": {"sent": grid.messages, "bytes": grid.bytes},
        "clients": len(trainers),
        "test_subjects": len(tests),
    }
    final = dict(zip(keys, result.arrays.to_numpy_ndarrays(), strict=True))
    return curve, final, facts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment")
    parser.add_argument("--framework", choices=("onion", "flower"), required=True)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--aggregate",
        choices=("float32", "float64"),
        default="float32",
        help="flower: float64 sums the aggregation in float64 (a diagnostic)",
    )
    args = parser.parse_args()

    code = _commit()
    scenario = _scenario(args.experiment, args.scenario, args.seed)
    if args.framework == "onion":
        curve, final, facts = run_onion(scenario)
    else:
        curve, final, facts = run_flower(scenario, args.aggregate)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "model.npz", **final)
    record = {
        "framework": args.framework,
        "experiment": args.experiment,
        "scenario": scenario.name,
        "seed": scenario.seed,
        "config_id": scenario.config_id,
        "code_version": code,
        "rounds": scenario.config.rounds,
        **facts,
        "peak_memory_bytes": _peak_memory_bytes(),
        "torch_threads": os.environ.get("OMP_NUM_THREADS"),
        "curve": {str(r): curve[r] for r in sorted(curve)},
    }
    (out / "benchmark.json").write_text(json.dumps(record, indent=2) + "\n")
    print(out / "benchmark.json")


if __name__ == "__main__":
    main()
