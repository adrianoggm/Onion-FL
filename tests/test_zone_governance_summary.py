"""Tests for the summary of the zone governance study (issue #291).

Hand-made configs and score tables only: nothing is trained, nothing reads data.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "zone_governance_summary", ROOT / "scripts" / "zone_governance_summary.py"
)
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)

ATTACK = {"name": "sign_flip", "fraction": 0.2, "scale": 5.0, "datasets": ["wesad"]}


def config(topology: str, sharing="fedavg", attack=None) -> dict:
    nodes = (
        [{"id": "fog_all"}]
        if "flat" in topology
        else [
            {"id": "fog_a1", "home": "swell"},
            {"id": "fog_b1", "home": "wesad"},
        ]
    )
    out = {
        "topology": {
            "name": topology,
            "root": {"id": "cloud"},
            "fog": {"nodes": nodes},
        },
        "learning": {"sharing": sharing},
    }
    return out | ({"attack": attack} if attack else {})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (config("zg_flat"), "flat"),
        (config("zg_four_fogs"), "four"),
        (config("zg_four_fogs", {"name": "zone", "level": "fog"}), "four_zone_heads"),
        (
            config("zg_four_fogs", {"name": "custom", "rules": {}}),
            "four_zone_adapters_heads",
        ),
        (config("zg_flat", attack=ATTACK), "flat_attack"),
        (config("zg_four_fogs_wesad_clip", attack=ATTACK), "four_wesad_clip_attack"),
        (config("zg_flat_clip"), "flat_clip"),
        (config("zg_four_fogs_wesad_dp"), "four_wesad_dp"),
        (config("zg_flat_dp"), "flat_dp"),
    ],
)
def test_each_run_is_labelled_with_its_arm(raw: dict, expected: str) -> None:
    assert summary.arm(raw) == expected


def test_every_planned_contrast_names_arms_of_the_experiment() -> None:
    arms = {
        "flat",
        "four",
        "four_zone_heads",
        "four_zone_adapters_heads",
        "flat_attack",
        "four_attack",
        "four_wesad_clip_attack",
        "flat_clip_attack",
        "four_wesad_clip",
        "flat_clip",
        "four_wesad_dp",
        "flat_dp",
        "four_all_clip_attack",  # the amendment's controls (§10)
        "four_all_dp",
    }
    planned = [c for study in summary.CONTRASTS.values() for c in study]
    assert {a for _, a, _, _ in planned} | {b for _, _, b, _ in planned} == arms
    assert sorted(cid for cid, *_, confirmatory in planned if confirmatory) == [
        "A1",
        "A2",
        "P1",
        "S1",
        "S2",
    ]


def test_nodes_take_the_side_of_the_wan_their_zone_is_on() -> None:
    homes = summary.fog_homes(config("zg_four_fogs")) | {"fog_all": None}
    sides = {
        node: summary.zone_of(node, homes)
        for node in (
            "fog_a1",
            "fog_b1",
            "fog_all",
            "cloud",
            "swell-3",
            "wesad-S2",
            "val-wesad-S4",
            "test-swell-1",
        )
    }
    assert sides == {
        "fog_a1": "swell",
        "fog_b1": "wesad",
        "fog_all": "dc",
        "cloud": "dc",
        "swell-3": "swell",
        "wesad-S2": "wesad",
        "val-wesad-S4": "wesad",
        "test-swell-1": "dc",
    }


def test_overall_weights_each_zone_by_its_test_rows() -> None:
    scores = {"swell": 0.5, "wesad": 0.8}
    assert summary.overall(scores, {"swell": 100, "wesad": 300}) == pytest.approx(0.725)


def rows(values: dict[str, list[float]]) -> list[dict]:
    """One row per arm and seed, the same score in every series."""
    return [
        {"arm": a, "seed": s, **{f"{x}_macro_f1": v for x in summary.SERIES}}
        for a, scores in values.items()
        for s, v in enumerate(scores)
    ]


def test_contrasts_pair_by_seed_and_adjust_within_a_study_and_series() -> None:
    base = [0.70, 0.72, 0.71, 0.69, 0.70, 0.73, 0.71, 0.70, 0.72, 0.71]
    table = {
        "flat": base,
        "four": base,  # S0: identical, so equivalent
        "four_zone_heads": [v + 0.10 for v in base],  # S1: clearly better
        "four_zone_adapters_heads": [v - 0.001 for v in base],
    }

    out = summary.contrasts(rows(table))

    sovereignty = {
        (c["id"], c["series"]): c for c in out if c["study"] == "sovereignty"
    }
    assert len(sovereignty) == 9  # 3 contrasts x 3 series; no other arm is there
    s1 = sovereignty[("S1", "wesad")]
    assert s1["delta"] == pytest.approx(0.10)
    assert s1["verdict"] == "different" and s1["p_adj"] >= s1["p_perm"]
    assert sovereignty[("S0", "swell")]["verdict"] == "equivalent"
    assert sovereignty[("S0", "swell")]["seeds_needed"] == 2  # no spread
    assert sovereignty[("S2", "overall")]["verdict"] == "equivalent"


def test_the_seed_rule_takes_the_largest_confirmatory_need_clamped() -> None:
    spread = [0.0, 0.3, -0.3, 0.2, -0.2, 0.1, -0.1, 0.25, -0.25, 0.05]
    table = {
        "flat": [0.7] * 10,
        "four": [0.7 + d for d in spread],  # S0 is noisy but not confirmatory
        "four_zone_heads": [0.7] * 10,
        "four_zone_adapters_heads": [0.7 + d / 30 for d in spread],
    }
    result = summary.contrasts(rows(table))

    rule = summary.seed_rule(result)

    assert rule["at"][2] == "S2"
    assert rule["n"] == min(max(rule["largest"], 10), 30)
    assert all(u["id"] != "S0" for u in rule["underpowered"])
