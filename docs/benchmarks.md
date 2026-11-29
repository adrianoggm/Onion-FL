# Comparing Onion-FL with other frameworks

A claim that Onion-FL is better or worse than another framework means nothing if anything other than the framework changes between the two runs. This page fixes what must stay equal, how to compare, and the tolerance, before any run. The first comparison is with Flower (issue #248).

## What must be identical

| Axis | Rule |
|---|---|
| Model | Same architecture and the same initial weights: the run seed's initial state, handed to both frameworks |
| Algorithm | Same server algorithm (flat FedAvg, weighted by each client's examples) and the same local update: optimizer, lr, momentum, weight decay, epochs, batch size, augmentation |
| Clients | Same partition and the same preprocessing (scaling fitted on the training portions only), the same test subjects |
| Randomness | Same seeds. Each client draws its batches, augmentations and dropout from its own stream, `node_rng(seed, client)`, on both sides |
| Participation | Every client in every round, so client selection changes only the order in which updates arrive |
| Schedule | Same rounds; the global model is evaluated after every round |
| Metrics | Global accuracy, macro-F1 and loss on the test subjects: each subject scored, then sample-weighted means (`reduce_reports`) |
| Hardware | Same machine, the same torch threads per process (`OMP_NUM_THREADS`), and the two frameworks' runs of a seed in the same batch of parallel jobs |

## How Flower is run

`scripts/flower_benchmark.py --framework flower` runs Flower's own `FedAvg` strategy (`flwr.serverapp.strategy`, Flower ≥ 1.21).
- **Flower's part.** Its `start` loop samples the nodes, sends each the global `ArrayRecord`, aggregates the replies with `aggregate_arrayrecords` weighted by `num-examples`, and calls a central `evaluate_fn` after every round. Each client is a Flower `ClientApp`.
- **No Ray.** Flower's simulation engine needs Ray, which is not used here. An in-memory `Grid` hands each message to its `ClientApp` in the same process, one client after another.
- **Onion-FL's part.** The clients, their data, the initial state, the trainer and the metric code are Onion-FL's.

So the comparison tests the federation layer, round loop and aggregation, with the client code held equal. It does not compare two independent training loops.

`--framework onion` runs the same scenario as `onion_fl run` does, in the same process wrapper. Both sides write `benchmark.json`, with the curve, the final model and the costs measured the same way.

## Tolerance, declared before the runs

**Learning equivalence.** For every seed and every round, the global accuracy and macro-F1 of the two frameworks differ by at most **0.02**, the project's equivalence margin. The largest weight difference of the final models is reported too.

Bit-identity is not expected:
- Onion-FL's `fedavg` sums in float64 and casts back;
- Flower's `aggregate_arrayrecords` sums in float32, in the order the replies arrive.

A two-round pilot on FEMNIST gave the same metrics to six decimals and final weights within 5·10⁻⁷.

**Cost** is compared separately and descriptively:
- **Time:** the wall time of the round loop. Onion-FL's `summary.json` `wall_seconds`; for Flower, its `start` call. Data loading is excluded from both.
- **Bytes:** for Onion-FL, the encoded frames its transports count; for Flower, the protobuf size of every message and reply.
- **Memory:** the peak working set of the process.

The two sides do not do the same work:
- Onion-FL also simulates the network links, emits the event log and runs hello and stop messages;
- the Flower side has no transport at all.

So a cost difference says what that machinery costs, not that one federation layer is faster.

## Locating a failure

`--aggregate float64` is a diagnostic, added after the first comparison failed. It leaves Flower's `FedAvg` and its loop unchanged, except that the weighted mean is computed as Onion-FL's `fedavg` does: in float64, with the clients in order, then cast back. Identical models under it mean the two federations differ only in the rounding of that sum.

## Comparisons

| Datasets | Onion-FL experiment | Seeds | Verdict | Results |
|---|---|---|---|---|
| FEMNIST (160 writers, MLP), CIFAR-10 (10 clients, Dir(0.5) and IID, NIID-Bench's CNN and recipe) | `experiments/femnist_flat.yaml`, `experiments/cifar10_cnn_aug.yaml` | 0–2 | FEMNIST and IID within 0.02. Dir(0.5) above it in 1–2 of 50 rounds per seed, up to 0.041. With the diagnostic, all three are bit-identical, so the only difference is Flower's float32 sum | [results/flower_benchmark/](../results/flower_benchmark/INDEX.md) |
