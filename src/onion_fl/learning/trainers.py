from __future__ import annotations

"""Local trainers and model initialisation (spec §7.3).

A trainer updates the model in place and reports what it did; the edge role
turns ``samples`` into simulated compute time and sends ``examples`` up as the
FedAvg weight. Initialisations run once on the coordinator's global model.
"""

import copy
import fnmatch
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator
from torch import nn
from torch.func import functional_call

from onion_fl.core.context import child_rng
from onion_fl.core.registry import Registry
from onion_fl.learning.model import group_of, load_arrays, state_arrays


class TrainError(ValueError):
    """A trainer or an initialisation cannot run with these inputs."""


class Samples(Protocol):
    X: np.ndarray  # float32[n, f]
    y: np.ndarray  # int64[n]


@dataclass(frozen=True)
class TrainResult:
    loss: float  # mean data loss over the processed samples
    samples: int  # samples processed (epochs × examples): what compute is charged for
    examples: int  # distinct local examples: the FedAvg weight
    batches: int
    aux: Mapping[str, np.ndarray] = field(default_factory=dict)  # sent with the update


def batches_of(n: int, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffled index batches covering ``range(n)`` once."""
    order = rng.permutation(n)
    return [order[i : i + batch_size] for i in range(0, n, batch_size)]


AUGMENTATIONS = ("pad_crop", "hflip")


def augment(
    model: nn.Module, x: torch.Tensor, kinds: Sequence[str], rng: np.random.Generator
) -> torch.Tensor:
    """A training batch of images, randomly cropped and/or flipped (NIID-Bench).

    ``pad_crop`` reflect-pads by 4 and crops back at a random offset; ``hflip``
    mirrors half the images. The draws come from the node's ``rng``, so a seed
    gives the same batches; evaluation never calls this.
    """
    if not kinds:
        return x
    shape = tuple(getattr(model, "input_shape", ()))
    if len(shape) != 3 or x.shape[1] != np.prod(shape):
        raise TrainError(
            f"augment needs a torch_module with input_shape (C, H, W) over all "
            f"the columns, got {shape or 'none'} for {x.shape[1]} columns"
        )
    n, (c, h, w) = len(x), shape
    img = x.reshape(n, c, h, w)
    if "pad_crop" in kinds:
        pad = 4  # ponytail: NIID-Bench's fixed padding; an option if another dataset needs it
        padded = F.pad(img, (pad, pad, pad, pad), mode="reflect")
        rows = torch.as_tensor(rng.integers(0, 2 * pad + 1, n))[:, None] + torch.arange(
            h
        )
        cols = torch.as_tensor(rng.integers(0, 2 * pad + 1, n))[:, None] + torch.arange(
            w
        )
        img = padded[
            torch.arange(n)[:, None, None, None],
            torch.arange(c)[None, :, None, None],
            rows[:, None, :, None],
            cols[:, None, None, :],
        ]
    if "hflip" in kinds:
        flip = torch.as_tensor(rng.random(n) < 0.5)[:, None, None, None]
        img = torch.where(flip, img.flip(-1), img)
    return img.reshape(n, -1)


def trainable(model: nn.Module, frozen: Sequence[str]) -> list[str]:
    """Parameter names whose group matches none of the ``frozen`` names or patterns."""
    return [
        name
        for name, _ in model.named_parameters()
        if not any(fnmatch.fnmatchcase(group_of(name), p) for p in frozen)
    ]


def frozen_keys(trainer: Any, keys: Iterable[str]) -> list[str]:
    """The ``keys`` of groups the trainer never trains (its ``frozen``)."""
    patterns = getattr(getattr(trainer, "params", None), "frozen", None) or ()
    return [
        k for k in keys if any(fnmatch.fnmatchcase(group_of(k), p) for p in patterns)
    ]


def _samples(data: Samples) -> tuple[torch.Tensor, torch.Tensor]:
    # writable: pandas 3's copy-on-write hands out read-only arrays, which torch
    # refuses to share (np.require copies only those)
    X = np.require(data.X, np.float32, "W")
    y = np.require(data.y, np.int64, "W")
    if len(X) == 0:
        raise TrainError("no samples to train on")
    if len(X) != len(y):
        raise TrainError(f"X has {len(X)} rows but y has {len(y)} labels")
    return torch.from_numpy(X), torch.from_numpy(y)


@contextmanager
def _training(
    models: Sequence[nn.Module], names: Sequence[str], rng: np.random.Generator
) -> Iterator[None]:
    """Train mode with gradients only on ``names``, dropout seeded from ``rng``.

    Dropout draws from torch's global RNG: it is seeded from the node's rng
    inside a fork, so runs are reproducible and the caller's state is kept.
    """
    wanted = set(names)
    saved = [{n: t.requires_grad for n, t in m.named_parameters()} for m in models]
    for module in models:
        module.train()
        for name, tensor in module.named_parameters():
            tensor.requires_grad_(name in wanted)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(rng.integers(2**63)))
            yield
    finally:
        for module, was in zip(models, saved, strict=True):
            for name, tensor in module.named_parameters():
                tensor.requires_grad_(was[name])


def proximal_term(
    model: nn.Module,
    received: Mapping[str, np.ndarray],
    mu: float,
    names: Sequence[str] | None = None,
) -> torch.Tensor:
    """FedProx penalty ``mu/2 · ||w − w_received||²`` over the given (default: all) parameters."""
    params = dict(model.named_parameters())
    total = torch.zeros(())
    for name in params if names is None else names:
        if name in received:
            anchor = torch.as_tensor(
                np.asarray(received[name]), dtype=params[name].dtype
            )
            total = total + ((params[name] - anchor) ** 2).sum()
    return 0.5 * mu * total


trainers = Registry("trainer")

OPTIMIZERS = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}


class StandardParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    local_epochs: PositiveInt = 1
    local_steps: PositiveInt | None = Field(
        None,
        description="Minibatches por ronda en lugar de épocas, como LEAF (5 de 10); "
        "si los datos se acaban, sigue con otra pasada barajada",
    )
    batch_size: PositiveInt = 32
    lr: float = Field(1e-3, gt=0)
    optimizer: Literal["adam", "sgd"] = "adam"
    weight_decay: float = Field(0.0, ge=0)
    momentum: float = Field(
        0.0, ge=0, lt=1, description="Momento de SGD; solo con optimizer sgd"
    )
    frozen: list[str] = Field(
        default_factory=list,
        description="Grupos que no se entrenan, por nombre o patrón (trunk, adapter.*)",
    )
    group_lr: dict[str, Annotated[float, Field(gt=0)]] = Field(
        default_factory=dict,
        description="Factor del lr por grupo, por nombre o patrón (trunk*: 0.1); "
        "para no entrenar un grupo, frozen",
    )
    augment: list[Literal["pad_crop", "hflip"]] = Field(
        default_factory=list,
        description="Aumento de imágenes solo al entrenar (torch_module con entrada "
        "(C, H, W)): pad_crop (relleno reflejado de 4 y recorte aleatorio), hflip "
        "(volteo horizontal)",
    )

    @model_validator(mode="after")
    def _momentum_is_for_sgd(self) -> StandardParams:
        if self.momentum and self.optimizer != "sgd":
            raise ValueError(f"momentum is an SGD option, not {self.optimizer!r}'s")
        return self


def make_optimizer(
    params: Mapping[str, Any], names: Sequence[str], p: StandardParams
) -> torch.optim.Optimizer:
    """The configured optimizer over ``names``, one group per lr factor."""
    extra = {"momentum": p.momentum} if p.optimizer == "sgd" else {}
    return OPTIMIZERS[p.optimizer](
        _param_groups(params, names, p), lr=p.lr, weight_decay=p.weight_decay, **extra
    )


def lr_factor(name: str, group_lr: Mapping[str, float]) -> float:
    """The factor of the first ``group_lr`` pattern matching ``name``'s group, else 1."""
    group = group_of(name)
    return next((f for p, f in group_lr.items() if fnmatch.fnmatchcase(group, p)), 1.0)


def _param_groups(
    params: Mapping[str, Any], names: Sequence[str], p: StandardParams
) -> list[dict[str, Any]]:
    """Optimizer groups: one per lr factor, so a continuation can move some slower."""
    by_factor: dict[float, list[Any]] = {}
    for name in names:
        by_factor.setdefault(lr_factor(name, p.group_lr), []).append(params[name])
    return [{"params": ps, "lr": p.lr * f} for f, ps in by_factor.items()]


@trainers.register(
    "standard",
    title="Estándar",
    description="Épocas locales de descenso por gradiente con entropía cruzada.",
    params=StandardParams,
    explain="Los grupos congelados no cambian: útil para afinar solo la cabeza sobre un tronco preentrenado.",
)
class Standard:
    Params: type[StandardParams] = StandardParams
    takes_unlabelled = True  # adds an objective's term to each batch (C5)
    _memory: tuple[str, ...] = ()  # attributes a diverged round rolls back
    _weights: tuple[str, ...] = ()  # the memory that holds model weights

    def __init__(self, **params: Any) -> None:
        self.params = self.Params(**params)

    def snapshot(self) -> dict[str, Any]:
        """What the edge restores if this round diverges."""
        return {name: copy.deepcopy(getattr(self, name)) for name in self._memory}

    def restore(self, saved: Mapping[str, Any]) -> None:
        for name, value in saved.items():
            setattr(self, name, value)

    def export_memory(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """The memory as arrays and a JSON-ready description, for a bundle (no pickles)."""
        arrays: dict[str, np.ndarray] = {}
        meta: dict[str, Any] = {}
        for name in self._memory:
            value = getattr(self, name)
            if value is None:
                meta[name] = {"kind": "none"}
            elif isinstance(value, nn.Module):
                meta[name] = {"kind": "module", "training": value.training}
                arrays |= {
                    f"{name}/{k}": v.detach().cpu().numpy()
                    for k, v in value.state_dict().items()
                }
            elif isinstance(value, Mapping):
                tensors = any(isinstance(v, torch.Tensor) for v in value.values())
                meta[name] = {"kind": "tensors" if tensors else "arrays"}
                arrays |= {
                    f"{name}/{k}": (
                        v.detach().cpu().numpy()
                        if isinstance(v, torch.Tensor)
                        else np.asarray(v)
                    )
                    for k, v in value.items()
                }
            else:
                meta[name] = {"kind": "scalar", "value": float(value)}
            if name in self._weights:  # restore.model governs it, not edge_state
                meta[name]["weights"] = True
        return arrays, meta

    def import_memory(
        self,
        arrays: Mapping[str, np.ndarray],
        meta: Mapping[str, Any],
        model: nn.Module,
    ) -> None:
        """Rebuild the memory from ``export_memory``; ``model`` gives the architecture.

        An entry ``meta`` leaves out keeps the trainer's own value.
        """
        for name in self._memory:
            if name not in meta:
                continue
            info = meta[name]
            part = {
                key.split("/", 1)[1]: np.asarray(value)
                for key, value in arrays.items()
                if key.split("/", 1)[0] == name
            }
            kind = info["kind"]
            if kind == "none":
                value: Any = None
            elif kind == "module":
                value = copy.deepcopy(model)
                value.load_state_dict({k: torch.as_tensor(v) for k, v in part.items()})
                value.train(bool(info["training"]))
            elif kind == "tensors":
                value = {k: torch.as_tensor(v) for k, v in part.items()}
            elif kind == "arrays":
                value = {k: v.copy() for k, v in part.items()}
            else:
                value = float(info["value"])
            setattr(self, name, value)

    def _check(self, received: Mapping[str, np.ndarray] | None) -> None:
        pass

    def _penalty(
        self, model: nn.Module, received: Any, names: Sequence[str]
    ) -> torch.Tensor | float:
        return 0.0

    def _batch_term(self, model: nn.Module, xb: torch.Tensor) -> torch.Tensor | float:
        """An extra loss on each batch (MOON's contrast); none by default."""
        return 0.0

    def train(
        self,
        model: nn.Module,
        data: Samples,
        received: Mapping[str, np.ndarray] | None = None,
        ctx: Any = None,
        unlabelled: Any = None,
    ) -> TrainResult:
        xs, ys = _samples(data)
        self._check(received)
        p = self.params
        names = trainable(model, p.frozen)
        if not names:
            raise TrainError(f"every parameter is frozen by {p.frozen}")
        params = dict(model.named_parameters())
        optimizer = make_optimizer(params, names, p)
        rng = ctx.rng if ctx is not None else np.random.default_rng(0)
        total, batches, seen = 0.0, 0, 0
        pool = 0 if unlabelled is None else unlabelled.size
        steps = p.local_steps
        # Every pass has at least one batch, so `steps` passes always suffice.
        epochs = p.local_epochs if steps is None else steps
        with _training([model], names, rng):
            for _ in range(epochs):
                if steps is not None and batches == steps:
                    break
                order = batches_of(len(xs), p.batch_size, rng)
                # One epoch covers the unlabelled pool once, a chunk per batch.
                chunks = (
                    np.array_split(rng.permutation(pool), len(order))
                    if pool
                    else [None] * len(order)
                )
                for idx, chunk in zip(order, chunks, strict=True):
                    if steps is not None and batches == steps:
                        break
                    optimizer.zero_grad()
                    xb = augment(model, xs[idx], p.augment, rng)
                    loss = F.cross_entropy(model(xb), ys[idx])
                    total += float(loss.item()) * len(idx)
                    extra = self._batch_term(model, xb)
                    if pool:  # the reported loss stays the supervised one
                        extra = extra + unlabelled.term(model, chunk)
                    (loss + self._penalty(model, received, names) + extra).backward()
                    optimizer.step()
                    batches += 1
                    seen += len(idx)
        samples = seen
        return TrainResult(
            loss=total / samples, samples=samples, examples=len(xs), batches=batches
        )


class FedProxParams(StandardParams):
    mu: float = Field(0.01, ge=0, description="Peso del término proximal")


@trainers.register(
    "fedprox",
    title="FedProx",
    description="Entrenamiento estándar más un término proximal hacia el modelo recibido.",
    params=FedProxParams,
    explain="Con datos heterogéneos limita cuánto se aleja cada edge del global (Li et al., 2020).",
)
class FedProx(Standard):
    Params = FedProxParams

    def _check(self, received: Mapping[str, np.ndarray] | None) -> None:
        if received is None:
            raise TrainError("fedprox needs the received global state")

    def _penalty(
        self, model: nn.Module, received: Any, names: Sequence[str]
    ) -> torch.Tensor:
        return proximal_term(model, received, self.params.mu, names)


class DittoParams(StandardParams):
    lam: float = Field(
        0.1, ge=0, description="λ: cuánto se ata el modelo personal al global"
    )
    personal_epochs: PositiveInt | None = Field(
        None, description="Épocas del modelo personal; por defecto local_epochs"
    )


@trainers.register(
    "ditto",
    title="Ditto",
    description="Entrena el global como standard y, aparte, un modelo personal atado al global.",
    params=DittoParams,
    explain=(
        "El modelo personal minimiza su pérdida más λ/2·‖v − w‖² hacia el global "
        "recibido; cada edge lo conserva entre rondas y se puntúa como 'personal' "
        "(Li et al., 2021)."
    ),
)
class Ditto(Standard):
    _memory = _weights = ("_personal",)
    takes_unlabelled = False  # its own loops add no unlabelled term
    Params = DittoParams

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._personal: nn.Module | None = None

    def train(
        self,
        model: nn.Module,
        data: Samples,
        received: Mapping[str, np.ndarray] | None = None,
        ctx: Any = None,
    ) -> TrainResult:
        if received is None:
            raise TrainError("ditto needs the received global state")
        if self._personal is None:
            self._personal = copy.deepcopy(model)  # the first global model
        result = super().train(model, data, received, ctx)
        p = self.params
        tied = FedProx(
            **p.model_dump(exclude={"lam", "personal_epochs", "local_epochs"}),
            local_epochs=p.personal_epochs or p.local_epochs,
            mu=p.lam,
        )
        # Its own stream: the global model trains exactly as with standard.
        rng = ctx.rng if ctx is not None else np.random.default_rng(0)
        own = tied.train(
            self._personal, data, received, SimpleNamespace(rng=child_rng(rng))
        )
        return TrainResult(
            loss=result.loss,
            samples=result.samples + own.samples,
            examples=result.examples,
            batches=result.batches + own.batches,
        )

    def personal(self) -> nn.Module | None:
        return self._personal


class APFLParams(StandardParams):
    alpha: float = Field(
        0.5, ge=0, le=1, description="Peso inicial del modelo personal en la mezcla"
    )
    adapt_alpha: bool = Field(True, description="Cada edge aprende su α")
    alpha_lr: float = Field(0.01, gt=0, description="Paso del descenso sobre α")

    @model_validator(mode="after")
    def _epochs_only(self) -> APFLParams:
        if self.local_steps is not None:
            raise ValueError(
                "apfl trains by local_epochs; local_steps is not supported"
            )
        return self


@trainers.register(
    "apfl",
    title="APFL",
    description="Mezcla un modelo personal con el global: α·v + (1−α)·w.",
    params=APFLParams,
    explain=(
        "En cada paso entrena el global w con sus datos y el personal v a través "
        "de la mezcla; con adapt_alpha cada edge ajusta su α (Deng et al., 2020)."
    ),
)
class APFL(Standard):
    _memory = ("alpha", "_v", "_w")
    takes_unlabelled = False  # its own loops add no unlabelled term
    _weights = ("_v", "_w")
    Params = APFLParams

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.alpha = self.params.alpha
        self._v: nn.Module | None = None
        self._w: dict[str, torch.Tensor] = {}

    def train(
        self,
        model: nn.Module,
        data: Samples,
        received: Mapping[str, np.ndarray] | None = None,
        ctx: Any = None,
    ) -> TrainResult:
        xs, ys = _samples(data)
        p = self.params
        names = trainable(model, p.frozen)
        if not names:
            raise TrainError(f"every parameter is frozen by {p.frozen}")
        if self._v is None:
            self._v = copy.deepcopy(model)
        w, v = dict(model.named_parameters()), dict(self._v.named_parameters())
        opt_w, opt_v = make_optimizer(w, names, p), make_optimizer(v, names, p)
        alpha = torch.tensor(self.alpha, requires_grad=p.adapt_alpha)
        rng = ctx.rng if ctx is not None else np.random.default_rng(0)
        side = child_rng(rng)  # dropout of the personal pass, apart from w's
        total, batches = 0.0, 0
        with _training([model, self._v], names, rng):
            for _ in range(p.local_epochs):
                for idx in batches_of(len(xs), p.batch_size, rng):
                    opt_w.zero_grad()
                    xb = augment(model, xs[idx], p.augment, rng)
                    loss = F.cross_entropy(model(xb), ys[idx])
                    loss.backward()
                    opt_w.step()
                    opt_v.zero_grad()
                    alpha.grad = None
                    # Uses w after this batch's step; Deng et al. take the previous
                    # iterate, as common implementations do not: the gap is one step.
                    mixed = {n: alpha * v[n] + (1 - alpha) * w[n].detach() for n in v}
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(int(side.integers(2**63)))
                        out = functional_call(self._v, mixed, (xb,))
                    F.cross_entropy(out, ys[idx]).backward()
                    opt_v.step()
                    if p.adapt_alpha:
                        with torch.no_grad():
                            alpha -= p.alpha_lr * alpha.grad
                            alpha.clamp_(0.0, 1.0)
                    total += float(loss.item()) * len(idx)
                    batches += 1
        self.alpha = float(alpha.detach())
        self._w = {n: t.detach().clone() for n, t in w.items()}
        seen = p.local_epochs * len(xs)
        return TrainResult(
            loss=total / seen,
            samples=2 * seen,  # the global and the personal model per batch
            examples=len(xs),
            batches=batches,
        )

    def personal(self) -> nn.Module | None:
        if self._v is None:
            return None
        out = copy.deepcopy(self._v)
        with torch.no_grad():
            for name, tensor in out.named_parameters():
                tensor.copy_(self.alpha * tensor + (1 - self.alpha) * self._w[name])
        return out


class FedRepParams(StandardParams):
    head_epochs: PositiveInt = Field(
        5, description="Épocas de la cabeza con el cuerpo congelado"
    )
    head: list[str] = Field(
        default_factory=lambda: ["head*"],
        description="Grupos que forman la cabeza, por nombre o patrón",
    )


@trainers.register(
    "fedrep",
    title="FedRep",
    description="Entrena primero la cabeza local y después el cuerpo compartido (local_epochs).",
    params=FedRepParams,
    explain=(
        "La cabeza se queda en el edge: exige una compartición que la mantenga "
        "local, como fedper; solo viaja la representación (Collins et al., 2021)."
    ),
)
class FedRep(Standard):
    takes_unlabelled = False  # its own loops add no unlabelled term
    Params = FedRepParams

    @property
    def local_groups(self) -> list[str]:
        return list(self.params.head)

    def train(
        self,
        model: nn.Module,
        data: Samples,
        received: Mapping[str, np.ndarray] | None = None,
        ctx: Any = None,
    ) -> TrainResult:
        p = self.params
        base = p.model_dump(exclude={"head_epochs", "head", "local_epochs", "frozen"})
        groups = {group_of(name) for name, _ in model.named_parameters()}
        body = sorted(
            g for g in groups if not any(fnmatch.fnmatchcase(g, h) for h in p.head)
        )
        head = Standard(
            **base, local_epochs=p.head_epochs, frozen=[*p.frozen, *body]
        ).train(model, data, received, ctx)
        rest = Standard(
            **base, local_epochs=p.local_epochs, frozen=[*p.frozen, *p.head]
        ).train(model, data, received, ctx)
        return TrainResult(
            loss=rest.loss,
            samples=head.samples + rest.samples,
            examples=rest.examples,
            batches=head.batches + rest.batches,
        )


class FedBABUParams(StandardParams):
    frozen: list[str] = Field(
        default_factory=lambda: ["head*"],
        description="Grupos congelados; por defecto la cabeza, que no se entrena",
    )


@trainers.register(
    "fedbabu",
    title="FedBABU",
    description="Solo aprende el cuerpo; la cabeza se queda como se inicializó.",
    params=FedBABUParams,
    explain=(
        "Se evalúa ajustando el modelo recibido con evaluation.edge.finetune y "
        "puntuándolo como 'finetuned' (Oh et al., 2022)."
    ),
)
class FedBABU(Standard):
    Params = FedBABUParams


class ScaffoldParams(StandardParams):
    optimizer: Literal["sgd"] = Field(
        "sgd", description="La actualización de c_i supone SGD"
    )


@trainers.register(
    "scaffold",
    title="SCAFFOLD",
    description="Corrige cada gradiente con las variables de control: g − c_i + c.",
    params=ScaffoldParams,
    explain=(
        "c viaja con el modelo global y c_i se queda en el edge, que calcula "
        "c_i⁺ = c_i − c + (x − y)/(K·η) y envía Δc_i = c_i⁺ − c_i (opción II de "
        "Karimireddy et al., 2020). Exige server_optimizer scaffold, que guarda c. "
        "Cada edge cuenta lo mismo, como en el artículo, no por muestras."
    ),
)
class Scaffold(Standard):
    Params = ScaffoldParams
    PREFIX = "scaffold/"
    sends_aux = True
    server_optimizer = "scaffold"
    uniform_weights = True  # the paper averages clients, not examples
    _memory = ("_c_i",)

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._c_i: dict[str, np.ndarray] = {}
        self._correction: dict[str, torch.Tensor] = {}

    def _penalty(
        self, model: nn.Module, received: Any, names: Sequence[str]
    ) -> torch.Tensor | float:
        # The gradient of <c − c_i, w> is c − c_i: the SCAFFOLD correction.
        params = dict(model.named_parameters())
        total: torch.Tensor | float = 0.0
        for name in names:
            if name in self._correction:
                total = total + (params[name] * self._correction[name]).sum()
        return total

    def train(
        self,
        model: nn.Module,
        data: Samples,
        received: Mapping[str, np.ndarray] | None = None,
        ctx: Any = None,
        unlabelled: Any = None,
    ) -> TrainResult:
        received = dict(received or {})
        names = trainable(model, self.params.frozen)
        start = state_arrays(model)
        c_i = {n: self._c_i.get(n, np.zeros_like(start[n])) for n in names}
        # No c (a local group, or a round the server never applied): no correction.
        c = {n: np.asarray(received.get(self.PREFIX + n, c_i[n])) for n in names}
        params = dict(model.named_parameters())
        self._correction = {
            n: torch.as_tensor(c[n] - c_i[n], dtype=params[n].dtype) for n in names
        }
        result = super().train(model, data, received, ctx, unlabelled)
        after = state_arrays(model)
        # Each parameter's own step size, so group_lr keeps (x − y)/(K·η) exact.
        scale = {
            n: result.batches * self.params.lr * lr_factor(n, self.params.group_lr)
            for n in names
        }
        new = {n: c_i[n] - c[n] + (start[n] - after[n]) / scale[n] for n in names}
        aux = {self.PREFIX + n: (new[n] - c_i[n]).astype(start[n].dtype) for n in names}
        self._c_i = new
        return replace(result, aux=aux)


class FedNovaParams(StandardParams):
    optimizer: Literal["sgd"] = Field(
        "sgd", description="La normalización por pasos supone SGD"
    )


@trainers.register(
    "fednova",
    title="FedNova",
    description="Entrenamiento estándar que envía además su actualización normalizada por pasos.",
    params=FedNovaParams,
    explain=(
        "Cada edge envía (y − x)/τ_i; el optimizador de servidor fednova aplica "
        "x + τ̄·d̄, así los edges que dan más pasos no arrastran el modelo "
        "(Wang et al., 2020). Exige server_optimizer fednova."
    ),
)
class FedNova(Standard):
    Params = FedNovaParams
    server_optimizer = "fednova"
    sends_aux = True

    def train(
        self,
        model: nn.Module,
        data: Samples,
        received: Mapping[str, np.ndarray] | None = None,
        ctx: Any = None,
        unlabelled: Any = None,
    ) -> TrainResult:
        start = state_arrays(model)
        result = super().train(model, data, received, ctx, unlabelled)
        after = state_arrays(model)
        names = trainable(model, self.params.frozen)
        steps = np.full(1, float(result.batches), dtype=np.float32)
        aux: dict[str, np.ndarray] = {}
        for n in names:
            aux[f"fednova/{n}"] = ((after[n] - start[n]) / result.batches).astype(
                start[n].dtype
            )
            # Per key, so a key only some datasets hold gets its holders' mean steps.
            aux[f"fednova_steps/{n}"] = steps
        return replace(result, aux=aux)


class FedDynParams(StandardParams):
    alpha: float = Field(0.01, gt=0, description="α del regularizador dinámico")


@trainers.register(
    "feddyn",
    title="FedDyn",
    description="Regularizador dinámico: término proximal más el gradiente que el edge recuerda.",
    params=FedDynParams,
    explain=(
        "Minimiza L_i(θ) − ⟨∇L_i(θ_i^{t−1}), θ⟩ + α/2·‖θ − θ^{t−1}‖² y actualiza "
        "su gradiente recordado; exige server_optimizer feddyn con el mismo α "
        "(Acar et al., 2021). Limitación: el edge actualiza su gradiente aunque su "
        "actualización se pierda, así que con rondas perdidas el estado del "
        "servidor se aparta del de los edges."
    ),
)
class FedDyn(Standard):
    Params = FedDynParams
    server_optimizer = "feddyn"
    uniform_weights = True  # θ̄ is the participants' plain mean
    _memory = ("_grad",)

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._grad: dict[str, torch.Tensor] = {}

    def _check(self, received: Mapping[str, np.ndarray] | None) -> None:
        if received is None:
            raise TrainError("feddyn needs the received global state")

    def _penalty(
        self, model: nn.Module, received: Any, names: Sequence[str]
    ) -> torch.Tensor:
        params = dict(model.named_parameters())
        total = proximal_term(model, received, self.params.alpha, names)
        for name in names:
            if name in self._grad:
                total = total - (params[name] * self._grad[name]).sum()
        return total

    def train(
        self,
        model: nn.Module,
        data: Samples,
        received: Mapping[str, np.ndarray] | None = None,
        ctx: Any = None,
        unlabelled: Any = None,
    ) -> TrainResult:
        result = super().train(model, data, received, ctx, unlabelled)
        params = dict(model.named_parameters())
        for name in trainable(model, self.params.frozen):
            if name not in received:
                continue
            anchor = torch.as_tensor(
                np.asarray(received[name]), dtype=params[name].dtype
            )
            drift = params[name].detach() - anchor
            previous = self._grad.get(name, torch.zeros_like(drift))
            self._grad[name] = previous - self.params.alpha * drift
        return result


class MoonParams(StandardParams):
    mu: float = Field(1.0, ge=0, description="Peso de la pérdida contrastiva")
    temperature: float = Field(0.5, gt=0, description="Temperatura τ del contraste")


@trainers.register(
    "moon",
    title="MOON",
    description="Contraste de modelo: la representación local se acerca a la del global y se aleja de la anterior.",
    params=MoonParams,
    explain=(
        "Suma μ·ℓ_con con similitud coseno entre las features del modelo local, "
        "las del global recibido y las del modelo local de la ronda anterior "
        "(Li et al., 2021). En la primera ronda no hay modelo anterior."
    ),
)
class Moon(Standard):
    Params = MoonParams
    shared_features = True  # the global model's features must reach the edge
    _memory = ("_previous",)  # _global is the model as received, rebuilt each round
    _weights = ("_previous",)

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._global: nn.Module | None = None
        self._previous: nn.Module | None = None

    def _batch_term(self, model: nn.Module, xb: torch.Tensor) -> torch.Tensor | float:
        if self._previous is None or self._global is None:
            return 0.0
        z = model.features(xb)
        with torch.no_grad():
            z_global = self._global.features(xb)
            z_previous = self._previous.features(xb)
        tau = self.params.temperature
        logits = torch.stack(
            [
                F.cosine_similarity(z, z_global, dim=-1) / tau,
                F.cosine_similarity(z, z_previous, dim=-1) / tau,
            ],
            dim=1,
        )
        target = torch.zeros(len(xb), dtype=torch.long)
        return self.params.mu * F.cross_entropy(logits, target)

    def train(
        self,
        model: nn.Module,
        data: Samples,
        received: Mapping[str, np.ndarray] | None = None,
        ctx: Any = None,
        unlabelled: Any = None,
    ) -> TrainResult:
        self._global = copy.deepcopy(model).eval()  # the model as received
        result = super().train(model, data, received, ctx, unlabelled)
        self._previous = copy.deepcopy(model).eval()
        return result


class StubParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shift: float = Field(1.0, description="Lo que se suma a cada peso")
    examples: PositiveInt = Field(10, description="Muestras que declara")
    noise: float = Field(
        0.0,
        ge=0,
        description="Desviación de un ruido por nodo (rng del nodo); 0 sin ruido",
    )


@trainers.register(
    "stub",
    title="Entrenador de prueba",
    description="No aprende: suma una constante a cada peso. Solo para tests de protocolo.",
    params=StubParams,
    explain="Permite comprobar rondas y agregación sin datos (docs/RULES.md).",
)
class Stub:
    def __init__(self, **params: Any) -> None:
        self.params = StubParams(**params)

    def train(
        self,
        model: nn.Module,
        data: Samples | None = None,
        received: Mapping[str, np.ndarray] | None = None,
        ctx: Any = None,
    ) -> TrainResult:
        rng = ctx.rng if ctx is not None else np.random.default_rng(0)
        with torch.no_grad():
            for tensor in model.parameters():
                tensor.add_(self.params.shift)
                if (
                    self.params.noise
                ):  # differs per node and round, still learns nothing
                    draw = rng.normal(0.0, self.params.noise, size=tuple(tensor.shape))
                    tensor.add_(torch.as_tensor(draw, dtype=tensor.dtype))
        n = self.params.examples
        return TrainResult(loss=0.0, samples=n, examples=n, batches=1)


# --- initialisation -----------------------------------------------------------------

inits = Registry("init")


class RandomParams(BaseModel):
    seed: int | None = Field(
        None, description="Semilla propia; sin ella vale la del experimento"
    )


@inits.register(
    "random",
    title="Aleatoria",
    description="Pesos aleatorios deterministas por parte del modelo.",
    params=RandomParams,
)
class RandomInit:
    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed

    def init(self, model: nn.Module, ctx: Any = None) -> list[str]:
        if self.seed is not None:
            model.init_parameters(self.seed)
        return list(model.state_dict())


class RestoreParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: bool = Field(
        True,
        description="Todos los pesos del padre: modelo global, zonas, modelos de "
        "los edges y la memoria del entrenador que guarda pesos",
    )
    preprocessing: bool = Field(True, description="El preprocesado congelado del padre")
    server_state: bool = Field(
        True,
        description="El estado del optimizador de servidor y el del algoritmo en "
        "el modelo global (la c de SCAFFOLD)",
    )
    edge_state: bool = Field(
        True,
        description="El resto del estado de cada edge: memoria del entrenador "
        "(c_i, α…) y su stream aleatorio",
    )


class RunInitParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run: str = Field(
        description="run_id del padre (en paths.runs), ruta a su carpeta, o "
        "experiment:<nombre>[/<escenario>] para la última ejecución con la misma semilla"
    )
    restore: RestoreParams = Field(default_factory=RestoreParams)


@inits.register(
    "run",
    title="Desde una ejecución",
    description="Continúa una ejecución anterior desde su bundle.",
    params=RunInitParams,
    explain=(
        "Verifica el run_hash del padre y restaura lo que pide restore: modelo, "
        "preprocesado, servidor y edges. La numeración de rondas continúa y el "
        "linaje queda en run.json. Los datasets nuevos ajustan su preprocesado y "
        "estrenan adaptador."
    ),
)
class RunInit:
    """The runner restores the parent's bundle; the model starts as a fresh build."""

    def __init__(self, run: str, restore: Any = None) -> None:
        self.run = run
        self.restore = RestoreParams.model_validate(restore or {})

    def init(self, model: nn.Module, ctx: Any = None) -> list[str]:
        return list(model.state_dict())


class CheckpointParams(BaseModel):
    path: str = Field(description="Fichero .npz con el estado (save_checkpoint)")
    groups: list[str] = Field(
        default_factory=lambda: ["*"], description="Grupos que se cargan"
    )


@inits.register(
    "checkpoint",
    title="Desde checkpoint",
    description="Carga grupos de un modelo guardado; el resto queda aleatorio.",
    params=CheckpointParams,
    explain="Transferencia: por ejemplo, partir del tronco de un baseline centralizado.",
)
class CheckpointInit:
    def __init__(self, path: str, groups: Sequence[str] = ("*",)) -> None:
        self.path, self.groups = Path(path), list(groups)

    def init(self, model: nn.Module, ctx: Any = None) -> list[str]:
        with np.load(self.path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        held = {group_of(key) for key in arrays}
        for pattern in self.groups:
            if not any(fnmatch.fnmatchcase(g, pattern) for g in held):
                raise TrainError(
                    f"{self.path} holds no group matching {pattern!r}: {sorted(held)}"
                )
        wanted = {
            key: value
            for key, value in arrays.items()
            if any(fnmatch.fnmatchcase(group_of(key), p) for p in self.groups)
        }
        loaded = load_arrays(model, wanted)
        if not loaded:
            raise TrainError(f"{self.path} has no key of this model in {self.groups}")
        return loaded


def save_checkpoint(model: nn.Module, path: str | Path) -> None:
    """Write the model state as an ``.npz`` that ``checkpoint`` can load."""
    np.savez(path, **state_arrays(model))
