from __future__ import annotations

"""The Onion-FL/Flower curve comparison of docs/benchmarks.md (#248)."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "flower_compare", Path(__file__).parents[1] / "scripts" / "flower_compare.py"
)
flower_compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flower_compare)


def run(*accuracies: float) -> dict:
    return {
        "curve": {
            str(r): {"accuracy": a, "macro_f1": a / 2}
            for r, a in enumerate(accuracies, 1)
        }
    }


def test_the_gap_is_the_largest_over_the_rounds():
    found = flower_compare.gaps(run(0.1, 0.5, 0.6), run(0.1, 0.53, 0.61))
    assert found["accuracy"] == pytest.approx(0.03)
    assert found["macro_f1"] == pytest.approx(0.015)


def test_a_round_missing_on_one_side_is_an_error():
    with pytest.raises(ValueError, match="missing"):
        flower_compare.gaps(run(0.1, 0.2), run(0.1))
