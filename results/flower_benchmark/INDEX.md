# Onion-FL against Flower: flat FedAvg (real data)

`scripts/flower_benchmark.py` was run on 2026-11-29: each scenario under Onion-FL and under Flower 1.39.0, on the same machine. The rules and the tolerance were fixed in [docs/benchmarks.md](../../docs/benchmarks.md) before the runs. Issue #248.

**Verdict.**
- **FEMNIST and CIFAR-10 IID pass:** all 6 pairs stay within the declared 0.02 in every round.
- **CIFAR-10 Dir(0.5) fails:** in 1 or 2 of its 50 rounds, each of the 3 seeds exceeds 0.02, by up to 0.041 in accuracy and 0.050 in macro-F1.

**The cause is pinned down: the float32 sum in Flower's aggregation.** Changing only that sum to Onion-FL's (float64, by client) makes Flower's loop give Onion-FL's models **bit for bit**, every round, in all 6 pairs checked. The gap is that rounding, amplified over 50 rounds of momentum SGD, and is not a protocol difference. The tolerance is not changed after the fact: Dir(0.5) stays a failure, with its cause found.

```bash
# OMP_NUM_THREADS=8, 3 jobs in parallel
python scripts/flower_benchmark.py experiments/femnist_flat.yaml --framework onion --seed 0 --out runs/benchmark/femnist_onion_0
python scripts/flower_benchmark.py experiments/femnist_flat.yaml --framework flower --seed 0 --out runs/benchmark/femnist_flower_0
python scripts/flower_benchmark.py experiments/cifar10_cnn_aug.yaml --scenario data.datasets.cifar10.options.partition=iid \
    --framework flower --seed 0 --out runs/benchmark/cifar10_iid_flower_0
python scripts/flower_benchmark.py ... --framework flower --aggregate float64 --out runs/diagnostic64/...   # the diagnostic
python scripts/flower_compare.py runs/benchmark --out results/flower_benchmark
```

## Setup

| | FEMNIST | CIFAR-10 |
|---|---|---|
| Experiment | `experiments/femnist_flat.yaml`: [`femnist_reference`](../femnist_reference/INDEX.md) under one server instead of four fogs | `experiments/cifar10_cnn_aug.yaml` ([`cifar10_cnn_aug`](../cifar10_cnn_aug/INDEX.md)): NIID-Bench's CNN and recipe |
| Clients | 160 writers; 40 test writers | 10 synthetic clients, Dir(0.5) (partition draw 0) and IID; the official test batch |
| Training | `modular_mlp`, 30 rounds of 1 epoch | 50 rounds of 10 epochs, SGD with momentum, augmentation |
| Seeds | 0–2 | 0–2 per partition |

On both sides:
- the clients, the data, the initial state, the trainer with each client's RNG stream, and the metric code are Onion-FL's;
- Flower contributes its `FedAvg` strategy and its `start` round loop, with an in-memory `Grid` (no Ray);
- every client trains in every round.

### Identity

The code for every run is commit `395650f`, with a clean tree; the diagnostic's is `a5e3935`, with a clean tree. `topology_id` `60f08e8ddbcfa14cc1e8f3aacbffc97e7a2765ee375a4c063b7a7333953289ee` holds for every run.

| Scenario | `config_id` | `data_id` |
|---|---|---|
| FEMNIST | `9a6d1fb00fb237e27a68579fceaa1213b70295ea677add86e378db6555910e8e` | `7d8238e25baf310766da9c287196bd4e42a45a3a709873d21edc89830d10ad20` |
| CIFAR-10 Dir(0.5) | `e025c2ef64812547427a30f051d46d4856ea302ce098a324a44923fa94c0a57a` | `9b532eefac6c222371863d1f210b9b855917f293b53f92f10f21a1c926f5a23f` |
| CIFAR-10 IID | `8883df246a2fd7c7330a506f9aad88cd58c8083aec9000c0516ba2653a3cf1c9` | `44a91b813d3dab9641d6d0782b5a9c21559099c35ea8cf6bc3e873ea235d22fe` |

Each Onion-FL run is signed:

| Scenario | Seed | `run_id` | `run_hash` |
|---|---|---|---|
| FEMNIST | 0 | `20261129T065505Z-1c3e4f28a69c` | `128389a720b436cdabd77545a91488232811cd01a5cca2fa96ef9a7586ed1355` |
| FEMNIST | 1 | `20261129T065505Z-ba735a99493c` | `d695d028da9e129068b2665a35e53c23e0ef047ce36bc0d753e4f33ed0a465c0` |
| FEMNIST | 2 | `20261129T065752Z-8e3ef99d0d25` | `033fd123e7c2dfbc211687c89ceb43dfa91eeeacb98eaf6214126a613a8d9f90` |
| Dir(0.5) | 0 | `20261129T070031Z-fe98bf468e2b` | `3d2cf04b164d02b49f62e9ae29bdae5e78688558b33c6cb74b39dc00dc020ccc` |
| Dir(0.5) | 1 | `20261129T070403Z-d346ffa90936` | `f9a93ef83bf91b06937e5685ad01e07fcf39aaea7d0647b2eb14d6704fb3a8ba` |
| Dir(0.5) | 2 | `20261129T074953Z-c29046bd80ee` | `f0882ac3eed435a4212fc04bea09668c6a414c2ef814239447fa48536c73e2a4` |
| IID | 0 | `20261129T083818Z-7faef6e799df` | `d64bb7fdaee1e30bb1d92df48f45ffdb97f942f1ae72736e74464db1d4a18586` |
| IID | 1 | `20261129T084151Z-c3d62982c7f4` | `74e7e32e09dc28d48c475cde00dd9a733e8b7d0b0b0ed96cbdf735c443f7ff4f` |
| IID | 2 | `20261129T092649Z-c43d6d595f97` | `32698e006c9b154c3526b3e165347ccf39191b2f45bd0f72093f597633774ea7` |

Flower runs have no `run_id`: they are not Onion-FL runs. Their `benchmark.json` records the commit, Flower's version and the `config_id`.

The CIFAR-10 Onion-FL runs reproduce the committed `cifar10_cnn_aug` runs. Dir(0.5) seed 0 ends at 0.6564, as it did there.

## Learning equivalence

| Scenario | Seed | Largest gap over the rounds (accuracy / macro-F1) | Rounds above 0.02 | Final accuracy (Onion-FL / Flower) | Largest final weight gap | Within 0.02 |
|---|---|---|---|---|---|---|
| FEMNIST | 0 | 0.0003 / 0.0003 | 0 of 30 | 0.5199 / 0.5200 | 1.4e-3 | yes |
| FEMNIST | 1 | 0.0002 / 0.0002 | 0 of 30 | 0.5175 / 0.5175 | 7.8e-4 | yes |
| FEMNIST | 2 | 0.0005 / 0.0004 | 0 of 30 | 0.5198 / 0.5194 | 8.2e-4 | yes |
| CIFAR-10 IID | 0 | 0.0064 / 0.0064 | 0 of 50 | 0.7158 / 0.7145 | 0.42 | yes |
| CIFAR-10 IID | 1 | 0.0070 / 0.0080 | 0 of 50 | 0.7056 / 0.7080 | 0.48 | yes |
| CIFAR-10 IID | 2 | 0.0074 / 0.0066 | 0 of 50 | 0.6996 / 0.6972 | 0.48 | yes |
| CIFAR-10 Dir(0.5) | 0 | 0.0384 / 0.0392 | 1 of 50 (round 37) | 0.6564 / 0.6611 | 0.28 | **no** |
| CIFAR-10 Dir(0.5) | 1 | 0.0206 / 0.0221 | 1 of 50 (round 15) | 0.6374 / 0.6415 | 0.43 | **no** |
| CIFAR-10 Dir(0.5) | 2 | 0.0406 / 0.0498 | 2 of 50 (largest at round 21) | 0.6306 / 0.6272 | 0.33 | **no** |

The pair-by-pair data are in [comparison.json](comparison.json), and each run's per-round curve is in `runs/<name>/benchmark.json`.

- **The two frameworks split at round 2 in every CIFAR-10 pair,** the first round that aggregates trained updates. After that, the weights drift apart chaotically, ending 0.3–0.5 apart, in IID as much as in Dir(0.5). The metrics still track each other.
- **In IID, the gap stays small** because the curve is smooth: between consecutive late rounds, accuracy moves at most 0.007.
- **In Dir(0.5), the curve itself jumps** by up to 0.055 between consecutive late rounds in a single Onion-FL run. Two trajectories that have drifted apart therefore cross 0.02 in an occasional round.
- **Over the last 10 rounds, the mean accuracies differ by at most 0.004,** and neither framework comes out ahead: final accuracy is higher with Flower on seeds 0 and 1 and with Onion-FL on seed 2.

## Diagnostic: the aggregation's sum

The diagnostic was added after the failure, to locate it: `--aggregate float64` runs Flower's `FedAvg` and its loop unchanged except for one step. The weighted mean replaces `aggregate_arrayrecords` (a float32 sum in reply order) with Onion-FL's `fedavg`: `sum(w · x) / sum(w)` in float64, with the clients in order, then cast back to float32. It was run on the three FEMNIST seeds and the three Dir(0.5) seeds.

| Scenario | Seeds | Largest gap over the rounds against Onion-FL | Final weight gap |
|---|---|---|---|
| FEMNIST | 0–2 | 0 (macro-F1 up to 1e-16, the rounding of its mean) | 0.0 |
| CIFAR-10 Dir(0.5) | 0–2 | 0 | 0.0 |

The models are identical bit for bit, so nothing else differs between the two federations: not the sampling, not the weights, not the client code, not the round loop. Details are in [diagnostic_float64/comparison.json](diagnostic_float64/comparison.json) and `runs/*_flower64_*/benchmark.json`.

## Cost

Measured as [docs/benchmarks.md](../../docs/benchmarks.md) says: the wall time of the round loop, the bytes of the messages, and the peak working set. Each scenario's 3 seeds give near-identical numbers, so each row shows the range.

| Scenario | Wall time (Onion-FL / Flower) | Messages | Bytes | Peak memory |
|---|---|---|---|---|
| FEMNIST, 30 rounds | 308–351 s / 76–114 s | 12,663 / 9,600 | 4.98 GB / 4.39 GB | 1.35 GB / 0.92 GB |
| CIFAR-10, 50 rounds | 2,890–2,966 s / 2,733–2,889 s | 1,236 / 1,000 | 289 MB / 250 MB | 2.95 GB / 2.95 GB |

- **The two sides do not do the same work.** Onion-FL also simulates the links, writes the signed event log and exchanges hello and stop messages: 236 extra messages on CIFAR-10 and 3,063 on FEMNIST. The Flower side has no transport.
- **When local training dominates the round (CIFAR-10),** that machinery costs Onion-FL 2–6 % of the wall time.
- **With 160 light clients (FEMNIST),** it costs about four times the time and 1.5 times the memory.
