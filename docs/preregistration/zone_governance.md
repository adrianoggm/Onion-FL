# Zone governance: pre-registration

Issue #291 (E4). This file is committed **before the pilot and the main run**. The INDEX of `results/zone_governance/` will cite its commit. Only the number of seeds (§6) is filled in after the pilot, in a separate commit, before any main run. Any other change after a main-run result is seen needs a new pre-registration, dated and committed, and the INDEX names both.

## 1. Question

Fog layers allow forms of governance that a flat federation cannot have: model parts that never leave a zone, and policies (a robust aggregator, central DP with its own ε) that only one zone applies. Does a per-zone policy beat its flat equivalent, in a statistically significant way, on the accuracy of the model each zone gets, and what does it cost the other zone?

Three sub-studies answer it:

- **Sovereignty.** Groups kept in the zone, so they never cross the WAN, against everything global.
- **Attack containment.** Attackers concentrated in one zone, with a robust aggregator only in that zone's fogs, against robust aggregation in the flat topology. The damage is measured in both zones (the blast radius).
- **Per-zone privacy.** Central DP at one zone's fogs only, against central DP over every edge in the flat topology, at the same ε.

## 2. What is fixed

Everything runs in `sim`. The experiment is `experiments/zone_governance.yaml`, committed with this file. The analysis is `scripts/zone_governance_summary.py`.

- **Data.** SWELL and WESAD (SWEET is out of scope). The roles of the technique comparisons (`roles.seed` 0): test subjects SWELL 1, 2, 12, 18, 19 and WESAD S6, S7, S10, identical in every arm and seed. Training: 18 SWELL subjects and 10 WESAD subjects, one edge each. The val subjects (SWELL 10, 25; WESAD S4, S11) are zone evaluators. Global scaler fitted on the training rows only.
- **Zones.** `four_fogs_swell_wesad_lossless` with the segregated placement (`mixing`, α = 0), as `techniques_drift`. The **SWELL zone** is `fog_a1` and `fog_a2` (9 SWELL edges each, 903 and 906 rows), the **WESAD zone** is `fog_b1` and `fog_b2` (5 WESAD edges each, 231 and 228 rows). A zone is the dataset's pair of fogs. The **WAN** is each fog's link to the cloud.
- **Flat equivalent.** `swell_wesad_flat_lossless`: the same links and devices, all 28 edges under one aggregator (`fog_all`) that belongs to no zone. Both topologies are written inline in the experiment, with their per-node aggregators.
- **Links.** Lossless (the `wifi` and `4g` presets without loss), so that every lost round comes from the policy and not from the network.
- **Protocol.** FedAvg at the cloud, server optimizer `replace`. Quorum 1.0 at the fogs, deadlines 120 s at the fogs and 300 s at the root, as the lossless family.
- **Learning**, not tuned for this study. The technique comparisons' modular MLP (adapter 64, trunk [64, 32], dropout 0.2; one adapter per dataset and one shared head `head.stress_binary`) and SGD trainer with lr 0.3, 10 local epochs, batch 32, 20 rounds. lr 0.3 is the rate of `techniques_robustness` and `techniques_privacy`, whose plugins and bounds this study reuses: their bound C = 1.0 is the median edge update norm under FedAvg at that rate, a training statistic. It was not re-measured at α = 0.
- **Codec** `json` on every link, as the family.

### Arms (12)

| Arm | Topology | Sharing | Policy | Attack |
|---|---|---|---|---|
| `flat` | flat | `fedavg` | none | none |
| `four` | four fogs | `fedavg` | none | none |
| `four_zone_heads` | four fogs | `zone` (heads at `level:fog`) | none | none |
| `four_zone_adapters_heads` | four fogs | `custom`: `adapter.*` and `head.*` at `level:fog` | none | none |
| `flat_attack` | flat | `fedavg` | none | WESAD |
| `four_attack` | four fogs | `fedavg` | none | WESAD |
| `four_wesad_clip_attack` | four fogs | `fedavg` | `norm_clip(1.0)` at `fog_b1`, `fog_b2` | WESAD |
| `flat_clip_attack` | flat | `fedavg` | `norm_clip(1.0)` at `fog_all` | WESAD |
| `four_wesad_clip` | four fogs | `fedavg` | `norm_clip(1.0)` at `fog_b1`, `fog_b2` | none |
| `flat_clip` | flat | `fedavg` | `norm_clip(1.0)` at `fog_all` | none |
| `four_wesad_dp` | four fogs | `fedavg` | `dp_fedavg(C 1.0, σ 0.5)` at `fog_b1`, `fog_b2` | none |
| `flat_dp` | flat | `fedavg` | `dp_fedavg(C 1.0, σ 0.5)` at `fog_all` | none |

`onion_fl plan experiments/zone_governance.yaml` validates the file: 12 distinct `config_id`s, 36 pilot scenarios.

- **Sovereignty.** With `zone`, each fog keeps its own head and only the adapters and the trunk cross the WAN. With the custom rules, each fog also keeps its own adapter, and only the trunk crosses. The flat equivalent keeps nothing anywhere: every group is global. Everything at `level:fog` is not an arm: the root would hold nothing, so it is no federation.
- **Attack.** `sign_flip` with scale 5, by 20 % of the WESAD edges only (2 of 10), drawn with the run seed. That is the strong attack of `techniques_robustness`, which collapsed FedAvg there. The attackers send x − 5·(y − x) from round 1. Which WESAD fog holds them changes with the seed (2–0, 1–1 or 0–2), the same way in every arm, because the draw depends only on the seed and the WESAD edge ids. The attack's new `datasets` option (commit `bc6ea46`) restricts the draw to WESAD. Before it, every dataset had attackers, so they could not be concentrated in one zone.
- **Robust aggregator.** `norm_clip` with bound 1.0. In `techniques_robustness` it was the most stable defence against this attack on both datasets. The selection aggregators (median, Krum, Multi-Krum, geometric median) depended on the seed there, because each fog holds few WESAD edges.
- **Privacy.** `dp_fedavg` with C = 1.0 and σ = 0.5, the level of `techniques_privacy` that kept learning (σ = 1.0 lost most rounds there). The zone arm protects only the WESAD edges: the SWELL edges have no guarantee. The flat arm protects every edge. The accountant's ε depends on σ, δ and the number of aggregations, not on how many children aggregate, so both arms have the same ε when every round aggregates. It is reported per run.

## 3. Hypotheses

All tests are two-sided. Each contrast is the per-seed difference of two arms, A − B. The **confirmatory** contrasts compare a per-zone policy with its flat equivalent (the issue's question). The others measure costs and damage, and are reported with the same machinery.

| Id | Contrast | Confirmatory | Reads as |
|---|---|---|---|
| S1 | `four_zone_heads` − `flat` | yes | cost or gain of zone heads |
| S2 | `four_zone_adapters_heads` − `flat` | yes | cost or gain of zone adapters and heads |
| S0 | `four` − `flat` | no | the topology alone, under FedAvg |
| A1 | `four_wesad_clip_attack` − `flat_clip_attack` | yes | zone defence against flat defence, under attack |
| A2 | `four_wesad_clip` − `flat_clip` | yes | the same, without attack: the price of each defence |
| A3 | `four_attack` − `four` | no | the attack's damage in the hierarchy, undefended |
| A4 | `flat_attack` − `flat` | no | the attack's damage in flat, undefended |
| A5 | `four_wesad_clip_attack` − `four_attack` | no | what the zone defence recovers |
| A6 | `flat_clip_attack` − `flat_attack` | no | what the flat defence recovers |
| P1 | `four_wesad_dp` − `flat_dp` | yes | zone DP against global DP, at the same ε |
| P2 | `four_wesad_dp` − `four` | no | the price of zone DP |
| P3 | `flat_dp` − `flat` | no | the price of global DP |

Each contrast is tested on three series (§4): the SWELL zone, the WESAD zone and `overall`. The **blast radius** of the attack is A3 and A4 on the SWELL zone, the zone without attackers.

- **H0 of equivalence for S0.** FedAvg weighted by samples at every level gives the flat average, so S0 should be equivalent within the margin.
- **Expected directions.** These are stated for reading, not used by the tests.
  - S1: a head per fog fits its dataset, so both zones may gain. S2: each fog's adapter sees half its dataset's edges, so both zones may lose.
  - A3, A4: the attackers poison the WESAD adapter first, which only WESAD edges hold (8 honest against 2 × 5 reversed), and the shared trunk and head second, so the SWELL zone may lose less.
  - A1 on the WESAD zone: both defences clip the same attackers, so it may be equivalent. On the SWELL zone the flat defence also clips the SWELL edges and the zone defence does not, so the zone defence may be better there.
  - P1 on the WESAD zone: the zone arm adds noise σC/m with m = 5 per fog, the flat arm with m = 28 (shared groups) or 10 (the WESAD adapter), so the zone arm may lose. On the SWELL zone the zone arm adds no noise, so it may win.

## 4. Metrics

All per run. The margin is ± 0.02 absolute for every macro-F1 and accuracy (below).

**Primary: the macro-F1 of the model each zone serves, on that zone's test subjects, at the end of round 20.**

- **The model a zone serves.** It is the final global model with the zone groups of the zone's fog laid over it (`bundle/nodes/<fog>.npz`, `zone/*`). Under `fedavg` sharing a fog keeps no groups, so it is the global model. In flat, `fog_all` serves both zones.
- **A zone of two fogs serves two models,** one per fog, under the sovereignty arms. Its score is the mean of the two.
- **The zone's test subjects** are its dataset's: SWELL 1, 2, 12, 18, 19 for the SWELL zone and WESAD S6, S7, S10 for the WESAD zone. Each model is scored per subject and weighted by rows, as the run's `global/<dataset>` is.
- **`overall`** scores every test subject with its own zone's model, weighted by rows. Under `fedavg` sharing it equals the run's `global/*`.
- **The check.** The summary script scores every run from its `model.npz` and bundle. On an arm without zone groups the score must equal the run's `global/<dataset>` within 1e-9, or the script stops.
- **Why not `global/*`.** Under `zone` sharing the global model has no trained head (README, "Global evaluation with personal or zone heads"), so its global score means nothing.

**Secondary**

1. Accuracy of the same models, per zone and `overall`.
2. **Lost rounds.** The root's rounds that ended in `round.quorum_failed`, and the count over every aggregator. Rounds can be lost here only when an edge diverges and sends an empty update (seen in #149 under the strong attack and under DP).
3. **Bytes across the WAN.** The bytes of every `message.sent` between two sides of a zone boundary. The SWELL side is its fogs, its edges and its val evaluators; the WESAD side the same; the cloud side is the cloud, `fog_all` and the test evaluators. In flat every edge message crosses. This is the benefit of sovereignty that accuracy cannot show.
4. **Groups across the WAN**, fixed by the design (`onion_fl plan`, `traffic`): all four under `fedavg`; the adapters and the trunk under `zone`; the trunk alone under the custom rules.
5. **ε** of central DP (δ = 1e-5, the largest over the aggregators of the run).
6. **Where the attackers sat** (attackers per fog) and the updates clipped by `norm_clip`.

**Margin.** ± 0.02 macro-F1 (and accuracy), the margin of the degradation study (#290) and of `techniques_paired`. The test subjects hold 628 SWELL rows and 172 WESAD rows, so 0.02 of accuracy is about 13 and 3 rows. A smaller change is not interpretable with five and three test subjects.

## 5. Analysis

Each series (SWELL zone, WESAD zone, `overall`) is analysed separately. α = 0.05. The pairing unit is the seed: all 12 arms share each seed, hence the same initial model, the same attackers and the same per-node random streams.

- **Per contrast** (`onion_fl.observability.stats`):
  - the mean Δ with a seeded 95 % paired-bootstrap CI;
  - `sd_diff` and Cohen's `d_z`;
  - `p_perm`, the sign-flip permutation p;
  - `p_adj`, Holm over the contrasts of one sub-study and one series: 3 for sovereignty, 6 for attack, 3 for privacy;
  - `p_tost` with the margin of §4;
  - the verdict: `equivalent` if TOST < α, else `different` if `p_adj` < α, else `inconclusive`.
- **The answer.** For each confirmatory contrast and zone, the INDEX says whether the per-zone policy is better than its flat equivalent (`different`, Δ > 0), worse (`different`, Δ < 0), equivalent or cannot tell. Its cost is read from the non-confirmatory contrasts of the same sub-study.
- **Families.** There is no correction across series or sub-studies. Each sub-study answers its own question, and the two zones are different users.
- **What "no difference" means.** Only `equivalent`. An `inconclusive` contrast is "cannot tell". A contrast that is significant and also inside the margin is `equivalent`, and the INDEX says when `p_adj` < α too: detectable but irrelevant.
- **Secondary metrics** are described per arm (means, and paired contrasts with the same functions where useful). None can turn a primary answer around.

## 6. Seeds

- **Pilot:** seeds 0, 1 and 2, all 12 arms (36 runs).
- **Rule**, decided now:
  - From the pilot's confirmatory contrasts (S1, S2, A1, A2, P1, on the three series), take each `sd_diff`.
  - For each, compute `seeds_needed(delta=0.02, sd=sd_diff)` (paired t-test, 80 % power, α = 0.05). A contrast with `sd_diff` = 0 needs 2.
  - n = the largest of them, clamped to [10, 30]. 30 is this machine's budget.
  - The confirmatory contrasts whose power at n (`paired_power`, from the pilot's `sd_diff`) is under 0.8 are listed here and in the INDEX as underpowered. Their `inconclusive` verdicts are no evidence of anything.
  - The non-confirmatory contrasts are not powered by the rule. Their power at n is reported.
- **Main-run seeds:** 100 … 100 + n − 1. They are disjoint from the pilot and the design check, whose runs never enter the confirmatory analysis.
- **n = 30**, seeds 100–129. The pilot (`results/zone_governance/pilot/`, 36 runs at `d4d8413`, clean tree) gave a largest `seeds_needed` of 32 (P1 on the SWELL zone, `sd_diff` 0.0385), so n is clamped to 30. Underpowered at n = 30: P1 on the SWELL zone (power 0.78). The other confirmatory contrasts need 2–24 seeds.

## 7. Exclusions

- A run that is not `finished`, or whose `run_hash` does not verify, is rerun once with the same seed and code.
  - If it fails again, that seed is dropped from **every** arm, because the contrasts pair all arms.
  - The INDEX lists every rerun and every dropped seed.
- A run whose `code_version` reads `commit: unknown` or `dirty: true` is rerun with the same seed at the run's commit on a clean tree, and its final model must be identical bit for bit. The INDEX lists them.
- No run is excluded for its result. A run in which edges diverge and rounds are lost stays in: that is the policy's effect.
- All runs come from one commit with a clean tree. If the code has to change mid-run, everything after the change is rerun.

## 8. Scope and cost decisions

- **Per-zone operator orders (#203)** are not measured. The issue names them among the forms of governance, not among its items. They act on the continual champion and challenger, which needs streams and a different experiment.
- **One robust aggregator and one noise level.** A second aggregator (the median) would add 4 arms, and a second σ 2 arms. The choices of §2 are the ones that kept learning in #149.
- **No uniform hierarchical policy** (the defence or DP at all four fogs). It would separate "hierarchy" from "per zone" for the attack and privacy arms, at 2 more arms. S0 already measures the hierarchy alone under FedAvg. The pilot may show this matters; adding the arms after the pilot needs a new pre-registration.
- **No local DP.** The issue asks for central DP at one fog. Local DP is per edge and needs no fog.
- **Two fogs per zone.** The zone groups are kept per fog (`level:fog`), so the sovereignty arms keep two heads (and two adapters) per zone. The topology family of the technique comparisons has two fogs per dataset. A one-fog-per-zone topology would make a zone one model, but it would be a new topology without precedent in the repository.
- **Lossless links.** Degradation is #290's question. Here a lost round can come only from the policy.

## 9. Before this file: the design check

- **Design check.** Seed 0 of seven arms (`flat`, `four`, `four_zone_heads`, `four_attack`, `four_wesad_clip_attack`, `four_wesad_dp`, `flat_dp`), run on 2026-11-18 on an uncommitted tree and looked at. It is not committed, and its runs never enter the analysis. It checked that:
  - the zone groups stay at the fogs (`plan`'s `traffic`: the adapters and the trunk cross the WAN under `zone`, the trunk alone under the custom rules);
  - the per-node aggregators reach the WESAD fogs only, and the attackers are WESAD edges only (one per WESAD fog at seed 0);
  - the summary script's rescoring equals `global/<dataset>` within 1e-9 on every arm without zone groups.
- **What it showed**, seen before this file and so not a test:
  - The undefended attack in four fogs lost 8 root rounds and fell to SWELL 0.40 and WESAD 0.26. The zone defence kept SWELL 0.59 and WESAD 0.72.
  - The WESAD zone scored 0.751 in five of the seven arms. That is the value `techniques_robustness` reported for FedAvg on WESAD with no spread over three seeds. Many WESAD contrasts may therefore have `sd_diff` near 0.
  - Bytes across the WAN: 201 MB in flat against 28 MB in four fogs.
- **Timing.** A run took 42–73 s of wall time alone on this PC (24 logical cores, other applications open, little free memory). The pilot measures it with 3 workers (§6).

## 10. Amendment (2026-11-19, after the pilot, before the main run)

The pilot's means were seen (§9 and the pilot folder). Nothing of the main run had been run or seen.

- **Two arms added**, the uniform hierarchical policy that §8 left out:
  - `four_all_clip_attack`: `norm_clip(1.0)` at all four fogs, under the WESAD attack;
  - `four_all_dp`: `dp_fedavg(C 1.0, σ 0.5)` at all four fogs.
- **Why.** A1 and P1 compare a per-zone policy in the hierarchy with the same policy in flat, so they mix two changes: the topology and applying the policy to one zone only. The new arms split them.
- **Four contrasts added, all non-confirmatory.** They do not change the confirmatory contrasts, the margin, the series or the seed rule:
  - A7 `four_all_clip_attack` − `flat_clip_attack`: the hierarchy, with the same defence everywhere;
  - A8 `four_wesad_clip_attack` − `four_all_clip_attack`: per zone against everywhere, in the hierarchy;
  - P4 `four_all_dp` − `flat_dp`: the hierarchy, with DP everywhere;
  - P5 `four_wesad_dp` − `four_all_dp`: per zone against everywhere, in the hierarchy.
- **Holm families.** The attack family grows from 6 to 8 contrasts and the privacy family from 3 to 5. That makes the confirmatory A1, A2 and P1 slightly more conservative than in §5.
- **Seeds.** The new arms were not piloted. n stays 30, the budget, so their power is reported, not planned.
- **Scope.** 14 arms × 30 seeds = 420 runs. The 12 original arms keep their `config_id`s.

