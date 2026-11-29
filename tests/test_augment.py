from __future__ import annotations

"""Training-time image augmentation (#294): a shape-preserving format test."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from onion_fl.learning.trainers import StandardParams, TrainError, augment

MODEL = SimpleNamespace(input_shape=(2, 5, 6))
X = torch.arange(6 * 60, dtype=torch.float32).reshape(6, 60)


def crops(img: torch.Tensor) -> list[torch.Tensor]:
    padded = F.pad(img[None], (4, 4, 4, 4), mode="reflect")[0]
    return [padded[:, i : i + 5, j : j + 6] for i in range(9) for j in range(9)]


def test_hflip_mirrors_some_rows_and_keeps_the_rest():
    out = augment(MODEL, X, ["hflip"], np.random.default_rng(0)).reshape(6, 2, 5, 6)
    img = X.reshape(6, 2, 5, 6)
    flipped = [torch.equal(o, i.flip(-1)) for o, i in zip(out, img, strict=True)]
    kept = [torch.equal(o, i) for o, i in zip(out, img, strict=True)]
    assert all(f or k for f, k in zip(flipped, kept, strict=True))
    assert any(flipped) and any(kept)


def test_pad_crop_returns_a_crop_of_the_reflect_padded_image():
    out = augment(MODEL, X, ["pad_crop"], np.random.default_rng(1)).reshape(6, 2, 5, 6)
    for o, i in zip(out, X.reshape(6, 2, 5, 6), strict=True):
        assert any(torch.equal(o, c) for c in crops(i))


def test_same_seed_same_batch_and_no_kinds_is_identity():
    a = augment(MODEL, X, ["pad_crop", "hflip"], np.random.default_rng(2))
    b = augment(MODEL, X, ["pad_crop", "hflip"], np.random.default_rng(2))
    assert torch.equal(a, b) and a.shape == X.shape
    assert augment(MODEL, X, [], np.random.default_rng(2)) is X


def test_augment_needs_an_image_model():
    with pytest.raises(TrainError, match="input_shape"):
        augment(SimpleNamespace(), X, ["hflip"], np.random.default_rng(0))
    with pytest.raises(ValueError):
        StandardParams(augment=["rotate"])
