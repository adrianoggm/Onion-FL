# Is the fog layer worth it?

Issue #292 (E5). This chapter puts together what the committed results say about the fog layer, the aggregators between the edges and the cloud. It answers when a hierarchy beats a flat federation, and when it does not. It uses only committed results, cited by folder. Where they cannot tell, it says so.

## Sources

| Study | Folder | What it varies | Seeds | Status |
|---|---|---|---|---|
| Four architectures | [`results/infrastructure_architectures/`](../results/infrastructure_architectures/INDEX.md) | Cloud-centralised (A) against edge–fog–cloud (B), heterogeneous devices (C) and a fog outage (D), nominal links | 5 | descriptive |
| Degradation × topology (#290) | [`results/degradation_topology/`](../results/degradation_topology/INDEX.md) | Flat, two levels and three levels × 9 degradation levels, on WESAD | 30 paired | pre-registered, confirmatory |
| Zone governance (#291) | [`results/zone_governance/`](../results/zone_governance/INDEX.md) | Per-zone sovereignty, defence and DP against their flat equivalents, on SWELL + WESAD | 30 paired | pre-registered, confirmatory |
| Technique comparisons (#293) | [`results/techniques_paired/`](../results/techniques_paired/INDEX.md) | Techniques against FedAvg on the four-fog topology | 10 paired | paired, not about the topology |

- **Methods.** The pre-registered studies compare arms by seed:
  - Δ with a paired-bootstrap CI;
  - a sign-flip p, Holm-adjusted;
  - TOST with a margin of ± 0.02 macro-F1, or ± 10 % for times and bytes.
- **What "equivalent" and "cannot tell" mean.** *Equivalent* means TOST below 0.05, and it is the only verdict that supports "no difference". *Cannot tell* is an inconclusive verdict.
- **Simulated infrastructure.** All times and bytes come from simulated, uncalibrated infrastructures (`sim`). They show what this model of the continuum predicts, not what real devices do (#197, #200).

## 1. Learning: the hierarchy neither helps nor hurts, except where the quorum bites

FedAvg weighted by samples at every level gives the flat average. Under nominal conditions the topologies therefore give the same model:
- in #290 the three topologies are equivalent at every seed, with Δ = 0;
- in #291 four fogs against flat (S0) is equivalent in both zones;
- the four architectures tie bit for bit (B and C).

Under degradation (#290, WESAD), the final macro-F1 is **equivalent** across topologies under:
- 5 % loss;
- `4g` latency;
- 20 % edge dropout with quorum 0.5;
- a fog crash;
- the WAN partition of a zone with autonomy.

It differs under three conditions:

| Condition | Effect | Why |
|---|---|---|
| Strict quorum (K = 1) with 20 % dropout | Flat −0.163 [−0.242, −0.089] against two levels; three levels −0.013 | One aggregator waiting for all 10 edges closes few rounds: flat loses 17.8 of 20 rounds, two levels 9.3, three levels 0.7 |
| 20 % loss | Flat +0.024 against two levels | Not robustness. Flat loses more of zone A's updates, and the test subjects happen to prefer a model without them |
| WAN partition without autonomy | Flat +0.037 | The same composition effect: flat loses zone A entirely. With autonomy the hierarchies close the gap (0.82–0.83) |

So the topology's effect on learning comes from **which updates make it**, not from any learning advantage of the hierarchy. The quorum is the only mechanism where the hierarchy protects learning: small groups close their rounds while one big group does not.

## 2. Time and traffic: the hierarchy wins clearly

| Measure | Flat | Hierarchy | Source |
|---|---|---|---|
| WAN traffic, nominal | 14 MB (WESAD) / 201 MB (SWELL + WESAD) | 3 MB / 29 MB, about 5–7× less | #290, #291 |
| WAN traffic, architectures | 198 MB (A) | 29 MB (B) | four architectures |
| Round time, architectures | 5.48 s (A) | 1.88 s (B), 2.9× faster | four architectures |
| Time to target, clean early rounds | ×1.15 against two levels | — | #290 (ln ratio 0.137, p_adj < 0.001) |
| Time to target, strict quorum | at least ×2.9 (17 of 30 censored) | three levels ×0.58 against two | #290 |
| Root rounds lost, 20 % loss | 12.1 | 5.9 (two) / 3.0 (three) | #290 |

- **Why the hierarchy is faster.** Each flat round pays the WAN latency to every edge, while the fogs gather their edges over the access links.
- **Two limits.** Under loss, the time contrasts are underpowered and inconclusive. Time to target cannot see the crash or the partition, which fall after the target is reached (#290 INDEX).

## 3. Resilience: three levels are the most robust; two levels pay for cross-zone failover

- **Fog crash.**
  - Flat has no fog to lose.
  - Two levels re-parents the crashed fog's edges across the WAN: its WAN traffic grows from 3 to 7 MB and its run from about 15 s to 94 s.
  - Three levels re-parents them locally, at 67 s with no extra WAN traffic.
  - Learning is equivalent in all three.
- **Partition of a zone.** Without autonomy, the cut zone stops learning in the hierarchies. With autonomy (#289) it keeps closing zone rounds, 10 in two levels and 20 in three, and the cloud reintegrates them.
- **Quorum.** Smaller groups (three levels) tolerate a strict quorum. Flat does not (§1).
- **Heterogeneous devices and an outage** (architectures C and D) slow every round down to the slowest device or the failover deadline, in the hierarchy too. The fog layer does not hide slow devices.

## 4. Governance: the hierarchy makes it possible, but it buys no accuracy

From #291 (SWELL + WESAD, 30 paired seeds):

| Policy | Against its flat equivalent | Cost |
|---|---|---|
| **Sovereignty:** heads kept in each zone | equivalent in both zones | none; WAN 28 MB |
| **Sovereignty:** adapters and heads kept in each zone (only the trunk crosses) | equivalent (SWELL −0.012, detectable but inside the margin) | WAN 21 MB against 201 MB flat |
| **Defence** (`norm_clip`) at the attacked zone only | equivalent in both zones | clips half as many updates (156 against 298) |
| **Central DP** at one zone only, at the same ε | **worse for the protected zone: −0.039** [−0.058, −0.023] | the other zone gets no protection |

- **An attack spreads across zones.** Undefended, an attack by 2 WESAD edges costs the WESAD zone 0.44 and the SWELL zone, which has no attackers, 0.205. The hierarchy alone does not contain it: the damage is the same as in flat, because the trunk and head are shared. A defence where the attackers are is enough.
- **Central DP prefers the flat federation.** Global DP over the 28 edges costs nothing measurable. DP at every fog is the worst arm (WESAD −0.086), because each fog averages only 5 noisy updates.

## 5. Decision matrix

The best choice depends on the deployment. "Not shown" means no committed study has measured it.

| Deployment | Recommendation | Evidence | Not shown |
|---|---|---|---|
| Limited or metered WAN | **Hierarchy** (two or three levels): 5–7× less WAN traffic and the same model | #290, #291, architectures | calibrated bandwidths |
| Many unreliable edges and a synchronous strict quorum | **Three levels** (small groups) | #290: 0.7 lost rounds against 17.8 for flat | other quorum values |
| Fog servers that can fail | **Three levels** (local failover) rather than two | #290 crash | non-leaf aggregator failover (not implemented) |
| Zones that can be cut off from the cloud | **Hierarchy with `autonomy`** | #290, #289 | the time it takes to reach the target after a cut |
| Data or model parts must stay in a zone | **Hierarchy with zone groups**: free in accuracy | #291 S1, S2 | heterogeneous zones beyond SWELL/WESAD |
| Attackers expected in a known zone | **Defence at that zone's fogs**, equivalent to a global defence | #291 A1, A8 | other attacks and other robust aggregators at 30 seeds |
| Central DP required | **Aggregate the noise over as many updates as possible** (flat or at the cloud), not per fog | #291 P1–P5 | DP at the root of a hierarchy (not run) |
| Good links, reliable nodes, no governance needs | **Any**: learning is equivalent. Choose on infrastructure cost | #290 nominal | the cost of the extra fog hosts |

## 6. Pareto front

Learning is equivalent in most settings, so the front is decided by the system metrics:

- **Flat is dominated** by the hierarchies on WAN traffic, round time and lost rounds in every degradation level of #290, at equivalent learning.
  - It is never better on a system metric there.
  - Its macro-F1 "wins" (20 % loss, partition without autonomy) come from the composition of subjects, not from the topology.
  - Its one real advantage is for central DP (§4).
- **Two and three levels tie** under nominal conditions, loss, latency, dropout and the partition.
  - Three levels is strictly better under the strict quorum and the fog crash.
  - It costs more aggregator hosts, which no study measured.
- So the front is **{three levels}**, with two levels on it only if extra hosts carry a cost. For central DP, flat joins it.

## 7. What could not be shown

- **Calibrated time and traffic numbers.** Every infrastructure is illustrative. Real hardware (#200) and the continuum fidelity benchmark (#201) are pending.
- **Time to target under loss.** It is underpowered: the seed rule asked for more than 1000 seeds.
- **Learning on a richer task.** The confirmatory topology study is WESAD only. CIFAR-10 was too expensive here (about 29 h) and stays exploratory.
- **The governance results are for one attack and one defence.** Sign-flip at s = 5 and `norm_clip`, on SWELL + WESAD.
- **The test sets are small.** Three WESAD and five SWELL test subjects. A margin of ± 0.02 is about 3 WESAD windows, so smaller effects are not interpretable.
- **Infrastructure cost.** The hosts, energy and operations of the extra fog layer are not measured anywhere.

## Bottom line

A fog layer is worth it for the system, not for the model. It cuts WAN traffic 5–7×, makes rounds faster, keeps learning going under strict quorums, cut links and failed fogs (three levels best), and lets zones keep model parts or apply their own defence at no cost in accuracy. It does not make the model better, and it is the wrong place for central DP.
