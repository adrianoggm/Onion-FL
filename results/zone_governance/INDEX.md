# Zone governance (#291)

**Question.** Fog layers allow governance that a flat federation cannot have:
- groups that never leave a zone;
- a robust aggregator that only one zone applies;
- central DP with its own ε at one zone.

Does a per-zone policy beat its flat equivalent, in a statistically significant way, on the model each zone gets, and at what cost?

The study is pre-registered in [`docs/preregistration/zone_governance.md`](../../docs/preregistration/zone_governance.md):
- the design was registered at `d4d8413`;
- the seeds and the amendment (§10), which added two uniform-policy controls, at `34ec046`, after the pilot and before the main run.

SWELL + WESAD on four fogs (two per dataset zone) against one flat aggregator. 14 arms, 30 paired seeds (100–129), 420 runs.

## Answer

1. **Sovereignty is free in accuracy.**
   - Keeping the heads in each zone (S1) is equivalent to flat FedAvg in both zones (|Δ| ≤ 0.002, TOST < 0.001).
   - Keeping the adapters and the heads (S2) costs the SWELL zone 0.012. That is detectable (p_adj 0.004) but inside the ± 0.02 margin, so equivalent.
   - The WAN traffic falls from 201 MB (flat) to 29 MB with the fogs, and to 21 MB when only the trunk crosses. Almost all of that saving comes from the hierarchy itself (S0: four fogs under FedAvg is equivalent to flat).
2. **A defence at the attacked zone only is as good as a defence everywhere.**
   - The attack is a sign-flip at s = 5 by 2 of the 10 WESAD edges.
   - Undefended, it costs the WESAD zone 0.44 macro-F1 and also the **SWELL zone, which has no attackers, 0.205**: the blast radius crosses zones through the shared trunk and head.
   - That damage is the same in flat and in four fogs (A3 vs A4), because a FedAvg tree is flat FedAvg.
   - `norm_clip(1.0)` only at the two WESAD fogs recovers everything (A5: +0.21 SWELL, +0.42 WESAD).
   - It is **equivalent** to the same defence at the flat aggregator in both zones (A1, |Δ| ≤ 0.004), and to the defence at all four fogs (A8).
   - Without an attack, its price is equivalent to that of the flat defence (A2).
   - It clips about half as many updates (156 against 298), because the SWELL edges are left alone.
3. **Per-zone DP is worse than global DP for the zone it protects.**
   - The arms are `dp_fedavg(C 1.0, σ 0.5)` at the WESAD fogs only and at the flat aggregator, with the same ε = 82.9.
   - The WESAD zone loses 0.039 with per-zone DP against global DP (P1, CI [−0.058, −0.023], p_adj 0.001, *different*). The SWELL zone and `overall` are equivalent.
   - Global DP over all 28 edges costs nothing measurable (P3, WESAD +0.004, equivalent).
   - Per-zone DP costs the WESAD zone 0.036 (P2), because each WESAD fog averages only 5 noisy updates.
   - DP at all four fogs is the worst arm: WESAD −0.086 and overall −0.031 against flat DP (P4).
   - **In this setting, the flat federation is the better place for central DP:** more updates share the noise. Per-zone DP also leaves the SWELL edges unprotected.

**Per-zone policy against its flat equivalent**, the confirmatory contrasts:

| | SWELL zone | WESAD zone | overall |
|---|---|---|---|
| S1 zone heads − flat | equivalent | equivalent | equivalent |
| S2 zone adapters + heads − flat | equivalent (−0.012, detectable) | equivalent | equivalent (−0.009, detectable) |
| A1 zone defence − flat defence, attacked | equivalent | equivalent | equivalent |
| A2 zone defence − flat defence, no attack | equivalent | equivalent | equivalent |
| P1 zone DP − global DP | equivalent | **worse: −0.039** | equivalent |

No per-zone policy beats its flat equivalent on accuracy. Sovereignty and the zone defence match it and cost no more. Per-zone DP loses.

## All contrasts

Each row gives Δ (arm A − arm B) with its 95 % paired-bootstrap CI, Holm-adjusted sign-flip p (over the contrasts of one sub-study and series), TOST p (margin ± 0.02) and the verdict. `contrasts.json` has everything, with `sd_diff`, `d_z`, Wilcoxon and `seeds_needed`.

| Id | Contrast | SWELL zone | WESAD zone | overall |
|---|---|---|---|---|
| S0 | `four` − `flat` | +0.000 equiv. | +0.000 equiv. | +0.000 equiv. |
| S1 | `four_zone_heads` − `flat` | −0.002 equiv. | −0.000 equiv. | −0.002 equiv. |
| S2 | `four_zone_adapters_heads` − `flat` | −0.012 [−0.019, −0.006] equiv. | +0.003 equiv. | −0.009 equiv. |
| A1 | `four_wesad_clip_attack` − `flat_clip_attack` | −0.004 equiv. | +0.001 equiv. | −0.003 equiv. |
| A2 | `four_wesad_clip` − `flat_clip` | −0.002 equiv. | +0.000 equiv. | −0.002 equiv. |
| A3 | `four_attack` − `four` | **−0.205** [−0.229, −0.184] | **−0.438** [−0.472, −0.399] | **−0.256** |
| A4 | `flat_attack` − `flat` | **−0.205** [−0.228, −0.183] | **−0.435** [−0.470, −0.396] | **−0.254** |
| A5 | `four_wesad_clip_attack` − `four_attack` | **+0.210** | **+0.418** | **+0.255** |
| A6 | `flat_clip_attack` − `flat_attack` | **+0.213** | **+0.413** | **+0.256** |
| A7 | `four_all_clip_attack` − `flat_clip_attack` | −0.001 equiv. | −0.001 equiv. | −0.001 equiv. |
| A8 | `four_wesad_clip_attack` − `four_all_clip_attack` | −0.003 equiv. | +0.002 equiv. | −0.001 equiv. |
| P1 | `four_wesad_dp` − `flat_dp` | +0.006 equiv. | **−0.039** [−0.058, −0.023] | −0.003 equiv. |
| P2 | `four_wesad_dp` − `four` | +0.002 equiv. | **−0.036** [−0.050, −0.024] | −0.006 equiv. |
| P3 | `flat_dp` − `flat` | −0.004 equiv. | +0.004 equiv. | −0.002 equiv. |
| P4 | `four_all_dp` − `flat_dp` | −0.015 [−0.030, −0.003] inconclusive | **−0.086** [−0.114, −0.061] | **−0.031** |
| P5 | `four_wesad_dp` − `four_all_dp` | **+0.022** [+0.008, +0.037] | **+0.047** [+0.026, +0.069] | **+0.027** |

All rows in bold are *different*, with p_adj between 0.001 and 0.022.

## Arms (means over 30 seeds)

| Arm | SWELL | WESAD | overall | Root lost rounds | WAN MB | Clipped |
|---|---|---|---|---|---|---|
| `flat` | 0.592 | 0.752 | 0.626 | 0.0 | 201 | 0 |
| `four` | 0.592 | 0.752 | 0.626 | 0.0 | 29 | 0 |
| `four_zone_heads` | 0.590 | 0.751 | 0.624 | 0.0 | 28 | 0 |
| `four_zone_adapters_heads` | 0.579 | 0.754 | 0.617 | 0.0 | 21 | 0 |
| `flat_attack` | 0.387 | 0.316 | 0.372 | 9.3 | 183 | 0 |
| `four_attack` | 0.387 | 0.313 | 0.371 | 9.4 | 24 | 0 |
| `four_wesad_clip_attack` | 0.597 | 0.731 | 0.626 | 0.0 | 29 | 156 |
| `flat_clip_attack` | 0.600 | 0.730 | 0.628 | 0.0 | 201 | 298 |
| `four_all_clip_attack` | 0.599 | 0.729 | 0.627 | 0.0 | 29 | 299 |
| `four_wesad_clip` | 0.595 | 0.751 | 0.628 | 0.0 | 29 | 132 |
| `flat_clip` | 0.597 | 0.751 | 0.630 | 0.0 | 201 | 287 |
| `four_wesad_dp` | 0.594 | 0.716 | 0.621 | 0.0 | 28 | 0 |
| `flat_dp` | 0.588 | 0.755 | 0.624 | 0.0 | 201 | 0 |
| `four_all_dp` | 0.573 | 0.669 | 0.593 | 0.0 | 28 | 0 |

- **ε.** It is 82.9 (δ = 1e-5) in every DP run, the same in all three DP arms.
- **Where the attackers sat** (the draw depends only on the seed): both in `fog_b1` in 6 seeds, both in `fog_b2` in 6, and split 1–1 in 18. The pilot's three seeds were all split.

## Power

The seed rule recomputed on the main run gives a largest `seeds_needed` of 52, for P1 on the WESAD zone (`sd_diff` 0.050). At n = 30 its power for Δ = 0.02 is 0.56. The pre-registration had listed P1 on the SWELL zone instead (pilot power 0.78).

P1 on the WESAD zone came out *different* anyway: its effect, −0.039, is about twice the margin. The only *inconclusive* contrast in the table, P4 on the SWELL zone, is non-confirmatory.

## Deviations from the pre-registration

1. **The main run was interrupted and completed.**
   - The session that launched it ended at 290 of 420 runs, on 2026-11-19.
   - Three runs it left unfinished were removed.
   - The 130 missing (arm, seed) pairs were run on 2026-11-28 at the same commit `34ec046`, with a clean tree.
   - All 420 runs are `finished`, and each pair appears once.
2. **One run was rerun** (§7): `four_attack` seed 126 (`20261119T160632Z-8cc5b277d57c`).
   - Its `code_version` read `unknown`: the `git` call has a 10 s limit and timed out under full CPU.
   - Rerun at `34ec046` with a clean tree, its model and scores are identical bit for bit. The replaced run is not committed.
3. **The rescoring check was narrowed.** The script checks its rescored zone score against the run's `global/<dataset>`.
   - In 3 runs (2 `flat_attack`, 1 `four_attack`), the attack lost the later rounds. The dataset's last global evaluation then predates the final model: in one run it is from round 8, while the model was last updated at round 16.
   - The check now applies only when that evaluation is of the final model. The metric itself is unchanged: the pre-registered one is the final model's score, and the script always rescores it.
   - The `stale_global_eval` column marks those runs. The change is in this folder's commit, after the runs.

## Identity

| | |
|---|---|
| experiment | `experiments/zone_governance.yaml`, 14 `config_id`s, seeds 100–129 |
| code | commit `34ec046`, clean tree, for all 420 runs (`run_metrics.csv`: `commit`, `dirty`) |
| analysis | `scripts/zone_governance_summary.py` at this folder's commit; `run_metrics.csv` (one row per run with `run_id`, `run_hash`, `topology_id`, `config_id`, `data_id`) and `contrasts.json` (contrasts and seed rule) |
| runs | `runs/<run_id>/`: signed `run.json` and `summary.json` of every run. The models, bundles and event files are not committed, so the rescoring needs the runs themselves |
| pilot | `pilot/`: 36 runs (seeds 0–2, the 12 original arms) at `d4d8413`, used only for the seed rule |

Reproduce: `onion_fl run experiments/zone_governance.yaml --workers 3` at `34ec046`, then the two commands in the summary script's docstring.
