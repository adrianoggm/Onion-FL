# CIFAR-10 FedAvg with NIID-Bench's CNN and training recipe (new framework, real data)

`experiments/cifar10_cnn_aug.yaml` and `experiments/cifar10_cnn_aug_partitions.yaml` were run on 2026-11-29 on CIFAR-10, with the same official python version as [`cifar10_cnn`](../cifar10_cnn/INDEX.md) (`cifar-10-python.tar.gz`, MD5 `c58f30108f718f92721af3b95e74349a`). Issues #294 and #247.

**IID reproduces NIID-Bench, and Dir(0.5) misses it by 3.2 points.**
- IID: 0.707 against NIID-Bench's 0.704.
- Dir(0.5): averaged over three partition draws, as NIID-Bench does, the gap is 3.2 points, just outside the ±3 check but inside the 95 % interval. Training-time augmentation was the main cause of the 15–18 point gap of `cifar10_cnn`.

```bash
onion_fl run experiments/cifar10_cnn_aug.yaml --workers 3              # OMP_NUM_THREADS=8 per worker
onion_fl run experiments/cifar10_cnn_aug_partitions.yaml --workers 3
onion_fl report runs --out report.html --metric accuracy --metric macro_f1 --by scenario
```

## Setup

It is `cifar10_cnn` with the three things NIID-Bench's code does and that run did not, set before the runs and not tuned:

- **Pixels:** in [0, 1], unstandardised (`scaler: none`), as NIID-Bench's `ToTensor()`.
- **Weight decay:** SGD with `weight_decay` 1e-5, NIID-Bench's `--reg` default.
- **Augmentation:** in training only, a reflect pad of 4 with a random 32×32 crop, then a random horizontal flip (NIID-Bench's `get_dataloader`). It uses the new trainer option `augment: [pad_crop, hflip]`. Evaluation sees the images as they are.

Everything else is unchanged:
- NIID-Bench's simple CNN (`torch_module` preset `niid_bench_cnn`);
- 10 synthetic clients;
- the official test batch (10,000 images);
- one `fedavg` server;
- 50 rounds of 10 local epochs, batch 64, SGD at lr 0.01 with momentum 0.9;
- seeds 0–2.

**The partition draws.** `cifar10_cnn_aug` keeps `partition_seed` 0 for every seed, like `cifar10_cnn`. NIID-Bench draws a new partition in each trial, because its `init_seed` also seeds `partition_data`. So `cifar10_cnn_aug_partitions` reruns Dir(0.5) on `partition_seed` 1 and 2, with seeds 0–2 each and nothing else changed. It was added after the first six runs, to explain the Dir(0.5) gap.

| Identity | Dir(0.5), draw 0 | IID | Dir(0.5), draw 1 | Dir(0.5), draw 2 |
|---|---|---|---|---|
| experiment | `cifar10_cnn_aug` | `cifar10_cnn_aug` | `cifar10_cnn_aug_partitions` | `cifar10_cnn_aug_partitions` |
| `config_id` | `e025c2ef64812547427a30f051d46d4856ea302ce098a324a44923fa94c0a57a` | `8883df246a2fd7c7330a506f9aad88cd58c8083aec9000c0516ba2653a3cf1c9` | `d2528af0cd77f81a0bb95aa65b0762330ad6632857fd7374f56fcd3d148fa86b` | `d3f71b4814fa3843b566ab84f32212296c6bd2753ee74e95b56d140015b43f46` |
| `data_id` | `9b532eefac6c222371863d1f210b9b855917f293b53f92f10f21a1c926f5a23f` | `44a91b813d3dab9641d6d0782b5a9c21559099c35ea8cf6bc3e873ea235d22fe` | `e82e197f643e2158754c9d48e9b9b3b5d6fe9eacbcf767147739a984d0bf1c49` | `ddf6912efa0ab82b116ef856c73c53da285a24c8ca33660bba1c629bdc43b52e` |
| `topology_id` | `60f08e8ddbcfa14cc1e8f3aacbffc97e7a2765ee375a4c063b7a7333953289ee` | same | same | same |
| code | commit `1ea37a0`, clean tree | same | commit `a1adce1`, clean tree | same |

The data of draw 0 and of IID are those of `cifar10_cnn` (same `data_id`s): `scaler` is applied after the cache.

| Partition | Seed | `run_id` | `run_hash` | Accuracy, round 50 |
|---|---|---|---|---|
| Dir(0.5), draw 0 | 0 | `20261128T234312Z-a21fddd7a25b` | `afbaa655d8d4a2a6d2c120f92912b1b2194ad7acfc7ef3270ebf34af8b97d1f4` | 0.6564 |
| Dir(0.5), draw 0 | 1 | `20261128T234312Z-f2b3af215efb` | `4c3ee0c297a1faf0da21f3bbc284c75fc45a112c04b9fd639e7e98a9a3c0ebed` | 0.6374 |
| Dir(0.5), draw 0 | 2 | `20261128T234312Z-17e69ef9faf3` | `13426ec572d5e6bf6c5a7794342a8d4da40b1d4858b35291ca72aa3609c2dffc` | 0.6306 |
| IID | 0 | `20261129T003144Z-5715d195ff8e` | `d760a821939ac2f1b3666b7422a289b288597de72801c04c49e310ff02a16821` | 0.7158 |
| IID | 1 | `20261129T003148Z-f3da7ed849f9` | `3c7a89244cc5f54353d124ab0f16c84023c53d0d44ad7918a9d53fbeaf622db6` | 0.7056 |
| IID | 2 | `20261129T003210Z-945cbb6bc65f` | `f93f6ee4b04f886ea7065ca83b7959b7bc4fc7b4c1ae5b9415d7135e297a167b` | 0.6996 |
| Dir(0.5), draw 1 | 0 | `20261129T013814Z-927bd0469971` | `78a2cc487f74b8ec13ab8ef61c1401184345f9068ba4925e187e99f29fa77b7c` | 0.6393 |
| Dir(0.5), draw 1 | 1 | `20261129T013814Z-0458e63c9eea` | `bf9da0d2f896ab291044084526c1c275d1e8d128707f9fd411cce252a5b39772` | 0.6552 |
| Dir(0.5), draw 1 | 2 | `20261129T013814Z-8f1b6590bdec` | `e822b6678998add77658138cd23c3795da6c977913e10e3224c5db98aba29e58` | 0.6304 |
| Dir(0.5), draw 2 | 0 | `20261129T022614Z-3254fa648872` | `41489b0befc4aac6ec72ab7db9f1ba01bba39a1adef59ff58fd03b9ded9e8813` | 0.6649 |
| Dir(0.5), draw 2 | 1 | `20261129T022618Z-c5373f649c1e` | `08f868eefc1e8b846b024edda7d7cee1ea955d75d017dac2c3910d1b59ec479f` | 0.6714 |
| Dir(0.5), draw 2 | 2 | `20261129T022620Z-4c56aa5983cf` | `f23f394bb80beccd1a837e7d05d00e7ef38aabc5d291fd518df4718bd83d493c` | 0.6612 |

## Results on the official test batch

Round 50, mean ± 95 % CI (Student t).

| Model | Dir(0.5) accuracy | Dir(0.5) macro-F1 | IID accuracy | IID macro-F1 |
|---|---|---|---|---|
| NIID-Bench recipe, draw 0 (3 seeds) | 0.641 ± 0.033 | 0.638 ± 0.038 | 0.707 ± 0.020 | 0.705 ± 0.020 |
| NIID-Bench recipe, draw 1 (3 seeds) | 0.642 ± 0.031 | 0.640 ± 0.031 | — | — |
| NIID-Bench recipe, draw 2 (3 seeds) | 0.666 ± 0.013 | 0.665 ± 0.012 | — | — |
| NIID-Bench recipe, mean of the 3 draws' means | 0.650 ± 0.035 | — | — | — |
| No augmentation, standardised pixels ([`cifar10_cnn`](../cifar10_cnn/INDEX.md)) | 0.500 ± 0.007 | 0.498 ± 0.006 | 0.553 ± 0.009 | 0.552 ± 0.009 |
| NIID-Bench FedAvg, simple CNN (Li et al., 2022, Table III; not run here) | 0.682 ± 0.007 | — | 0.704 ± 0.002 | — |

- **IID passes the ±3 point check:** 0.707, 0.3 points above NIID-Bench.
- **Dir(0.5) misses it by 0.2 points beyond the margin.**
  - The mean over three partition draws, as NIID-Bench reports it, is 0.650, 3.2 points short.
  - The 95 % interval over the draws (0.615–0.685) contains 0.682.
  - Draw 0 alone is 4.1 points short; draw 2 alone, 1.6.
- **The recipe closes 14–15 points of the old gap.** Against `cifar10_cnn` it adds 14.1 points on Dir(0.5) draw 0 and 15.4 on IID.
  - The overfitting is gone: the test loss at round 50 is 0.85 on IID (it was 3.7–3.8) and 1.02 on Dir(0.5) draw 0 (it was 3.2).
  - The accuracy still rises slowly at round 50. The best round is at most 0.008 above round 50.
- **What the partition draw explains, and what it does not.**
  - The draw moves FedAvg by up to 2.5 points: 0.641, 0.642 and 0.666.
  - The skew of the labels does not predict it. Draw 0 is the most skewed of the first six draws, with a mean client label entropy of 2.00 bits; draws 1 and 2 have 2.34 and 2.26 bits. Yet the less skewed draw 1 scores the same as draw 0.
  - So the remaining gap is not explained by a harder partition alone.
- **Differences that remain, none tested.**
  - NIID-Bench's partitions are not these ones: its draws use numpy's global state, ours a `default_rng(partition_seed)`.
  - With three draws, the interval is ±3.5 points. Each partition costs three runs of 48 minutes, so narrowing it was left out.
  - NIID-Bench's ± is over its trials and seems to be a standard deviation. It is much tighter than the spread over partitions seen here, which suggests its trials vary less than ours.
- **Time.** Each run took about 48 minutes of wall time, three in parallel with 8 torch threads each on 24 logical cores.

## Files

- `<run_id>/`: `run.json` (identity, config, `run_hash`) and `summary.json` of each run.
- `report.html`: accuracy and macro-F1 per round for each scenario, mean ± CI over the seeds.

`events.jsonl`, `model.npz` and the continuation bundle are left out, and `host` and `pid` are removed from `run.json`. As a result, `verify_run` cannot check these copies.
