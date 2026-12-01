from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import torch

from mamba_ssm.fhe.ckks_backend import CKKSArray, OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig


TOY_MAMBA2_PARAMETER_NAMES = (
    "w_x",
    "w_b",
    "w_c",
    "w_dt",
    "b_dt",
    "w_z",
    "d_skip",
    "w_out",
    "b_out",
    "a",
)


@dataclass
class ToyMamba2TrainConfig:
    steps: int = 3
    lr: float = 0.05

    def validate(self) -> None:
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if self.lr <= 0:
            raise ValueError("lr must be positive")

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass
class ToyMamba2TrainingResult:
    mode: str
    losses: list[float]
    final_params: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class ToyMamba2TrainingComparison:
    plaintext: ToyMamba2TrainingResult
    client_assisted_fhe: ToyMamba2TrainingResult
    fully_encrypted_fhe: ToyMamba2TrainingResult
    max_client_param_abs_error: float
    max_fully_param_abs_error: float
    max_client_loss_abs_error: float
    max_fully_loss_abs_error: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class _DualScalar:
    value: CKKSArray
    grads: dict[str, CKKSArray]
    plain_value: float | None = None


def default_toy_mamba2_parameters() -> dict[str, float]:
    return {
        "w_x": 0.12,
        "w_b": 0.08,
        "w_c": 0.09,
        "w_dt": 0.05,
        "b_dt": 0.01,
        "w_z": 0.07,
        "d_skip": 0.10,
        "w_out": 0.20,
        "b_out": 0.0,
        "a": -0.05,
    }


def default_toy_mamba2_dataset() -> list[tuple[list[float], float]]:
    return [
        ([0.20, -0.10], 0.03),
        ([0.05, 0.15], -0.02),
    ]


def _coerce_initial_params(params: Mapping[str, float] | None) -> dict[str, float]:
    values = default_toy_mamba2_parameters() if params is None else dict(params)
    missing = set(TOY_MAMBA2_PARAMETER_NAMES) - set(values)
    extra = set(values) - set(TOY_MAMBA2_PARAMETER_NAMES)
    if missing:
        raise ValueError(f"Missing toy Mamba2 parameters: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected toy Mamba2 parameters: {sorted(extra)}")
    return {name: float(values[name]) for name in TOY_MAMBA2_PARAMETER_NAMES}


def _coerce_dataset(
    dataset: Sequence[tuple[Sequence[float], float]] | None,
) -> list[tuple[list[float], float]]:
    items = default_toy_mamba2_dataset() if dataset is None else dataset
    out: list[tuple[list[float], float]] = []
    for sequence, target in items:
        if len(sequence) < 1:
            raise ValueError("Toy Mamba2 sequences must be non-empty")
        out.append(([float(value) for value in sequence], float(target)))
    if not out:
        raise ValueError("Toy Mamba2 dataset must be non-empty")
    return out


def _poly_silu_plain(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x + 0.25 * x * x


def _poly_softplus_plain(x: torch.Tensor) -> torch.Tensor:
    return 0.6931471805599453 + 0.5 * x + 0.125 * x * x


def _poly_exp_plain(x: torch.Tensor) -> torch.Tensor:
    return 1.0 + x + 0.5 * x * x


def toy_mamba2_forward_plain(
    params: Mapping[str, torch.Tensor | float],
    sequence: Sequence[float],
) -> torch.Tensor:
    dtype = torch.float64
    first = next(iter(params.values()))
    if isinstance(first, torch.Tensor):
        dtype = first.dtype
        device = first.device
    else:
        device = None

    p = {
        name: value
        if isinstance(value, torch.Tensor)
        else torch.tensor(float(value), dtype=dtype, device=device)
        for name, value in params.items()
    }
    state = torch.zeros((), dtype=dtype, device=device)
    pred = torch.zeros((), dtype=dtype, device=device)
    for token in sequence:
        u = torch.tensor(float(token), dtype=dtype, device=device)
        x_proj = p["w_x"] * u
        b_proj = p["w_b"] * u
        c_proj = p["w_c"] * u
        dt = _poly_softplus_plain(p["w_dt"] * u + p["b_dt"])
        gate = _poly_silu_plain(p["w_z"] * u)
        d_a = _poly_exp_plain(dt * p["a"])
        state = state * d_a + dt * b_proj * x_proj
        y = state * c_proj + p["d_skip"] * x_proj
        pred = p["w_out"] * (y * gate) + p["b_out"]
    return pred


def train_plaintext_toy_mamba2(
    cfg: ToyMamba2TrainConfig | None = None,
    *,
    initial_params: Mapping[str, float] | None = None,
    dataset: Sequence[tuple[Sequence[float], float]] | None = None,
) -> ToyMamba2TrainingResult:
    cfg = ToyMamba2TrainConfig() if cfg is None else cfg
    cfg.validate()
    samples = _coerce_dataset(dataset)
    params = {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for name, value in _coerce_initial_params(initial_params).items()
    }
    losses: list[float] = []

    for step in range(cfg.steps):
        sequence, target = samples[step % len(samples)]
        pred = toy_mamba2_forward_plain(params, sequence)
        error = pred - torch.tensor(target, dtype=torch.float64)
        loss = 0.5 * error * error
        losses.append(float(loss.detach()))
        loss.backward()
        with torch.no_grad():
            for param in params.values():
                if param.grad is not None:
                    param -= cfg.lr * param.grad
                    param.grad = None

    return ToyMamba2TrainingResult(
        mode="plaintext",
        losses=losses,
        final_params={name: float(value.detach()) for name, value in params.items()},
    )


def _encrypted_constant(value: float, backend: OpenFHECKKSBackend) -> _DualScalar:
    return _DualScalar(backend.encrypt_scalar(value), {}, float(value))


def _encrypted_variable(
    name: str,
    value: CKKSArray,
    backend: OpenFHECKKSBackend,
    *,
    plain_value: float | None = None,
) -> _DualScalar:
    return _DualScalar(value, {name: backend.encrypt_scalar(1.0)}, plain_value)


def _encrypted_input(value: float, backend: OpenFHECKKSBackend) -> _DualScalar:
    return _DualScalar(backend.encrypt_scalar(value), {}, None)


def _merge_add_grads(
    a: Mapping[str, CKKSArray],
    b: Mapping[str, CKKSArray],
    backend: OpenFHECKKSBackend,
) -> dict[str, CKKSArray]:
    out: dict[str, CKKSArray] = dict(a)
    for name, grad in b.items():
        out[name] = backend.add(out[name], grad) if name in out else grad
    return out


def _dual_add(a: _DualScalar, b: _DualScalar, backend: OpenFHECKKSBackend) -> _DualScalar:
    if b.plain_value is not None:
        value = backend.add_plain(a.value, b.plain_value)
    elif a.plain_value is not None:
        value = backend.add_plain(b.value, a.plain_value)
    else:
        value = backend.add(a.value, b.value)
    plain_value = None
    if a.plain_value is not None and b.plain_value is not None:
        plain_value = a.plain_value + b.plain_value
    return _DualScalar(value, _merge_add_grads(a.grads, b.grads, backend), plain_value)


def _dual_add_plain(a: _DualScalar, value: float, backend: OpenFHECKKSBackend) -> _DualScalar:
    plain_value = None if a.plain_value is None else a.plain_value + float(value)
    return _DualScalar(backend.add_plain(a.value, float(value)), dict(a.grads), plain_value)


def _dual_neg(a: _DualScalar, backend: OpenFHECKKSBackend) -> _DualScalar:
    return _DualScalar(
        backend.neg(a.value),
        {name: backend.neg(grad) for name, grad in a.grads.items()},
        None if a.plain_value is None else -a.plain_value,
    )


def _dual_sub(a: _DualScalar, b: _DualScalar, backend: OpenFHECKKSBackend) -> _DualScalar:
    return _dual_add(a, _dual_neg(b, backend), backend)


def _dual_mul_plain(a: _DualScalar, value: float, backend: OpenFHECKKSBackend) -> _DualScalar:
    value = float(value)
    return _DualScalar(
        backend.mul_plain(a.value, value),
        {name: backend.mul_plain(grad, value) for name, grad in a.grads.items()},
        None if a.plain_value is None else a.plain_value * value,
    )


def _mul_grad_by_node(
    grad: CKKSArray,
    node: _DualScalar,
    backend: OpenFHECKKSBackend,
) -> CKKSArray:
    if node.plain_value is not None:
        return backend.mul_plain(grad, node.plain_value)
    return backend.mul(grad, node.value)


def _dual_mul(a: _DualScalar, b: _DualScalar, backend: OpenFHECKKSBackend) -> _DualScalar:
    if a.plain_value is not None:
        value = backend.mul_plain(b.value, a.plain_value)
    elif b.plain_value is not None:
        value = backend.mul_plain(a.value, b.plain_value)
    else:
        value = backend.mul(a.value, b.value)

    grads: dict[str, CKKSArray] = {}
    for name in set(a.grads) | set(b.grads):
        terms = []
        if name in a.grads:
            terms.append(_mul_grad_by_node(a.grads[name], b, backend))
        if name in b.grads:
            terms.append(_mul_grad_by_node(b.grads[name], a, backend))
        grads[name] = terms[0] if len(terms) == 1 else backend.add(terms[0], terms[1])

    plain_value = None
    if a.plain_value is not None and b.plain_value is not None:
        plain_value = a.plain_value * b.plain_value
    return _DualScalar(value, grads, plain_value)


def _dual_poly_silu(x: _DualScalar, backend: OpenFHECKKSBackend) -> _DualScalar:
    return _dual_add(
        _dual_mul_plain(x, 0.5, backend),
        _dual_mul_plain(_dual_mul(x, x, backend), 0.25, backend),
        backend,
    )


def _dual_poly_softplus(x: _DualScalar, backend: OpenFHECKKSBackend) -> _DualScalar:
    return _dual_add_plain(
        _dual_add(
            _dual_mul_plain(x, 0.5, backend),
            _dual_mul_plain(_dual_mul(x, x, backend), 0.125, backend),
            backend,
        ),
        0.6931471805599453,
        backend,
    )


def _dual_poly_exp(x: _DualScalar, backend: OpenFHECKKSBackend) -> _DualScalar:
    return _dual_add_plain(
        _dual_add(x, _dual_mul_plain(_dual_mul(x, x, backend), 0.5, backend), backend),
        1.0,
        backend,
    )


def _toy_mamba2_forward_encrypted(
    params: Mapping[str, _DualScalar],
    sequence: Sequence[float],
    backend: OpenFHECKKSBackend,
) -> _DualScalar:
    state = _encrypted_constant(0.0, backend)
    pred = _encrypted_constant(0.0, backend)
    for token in sequence:
        u = _encrypted_input(token, backend)
        x_proj = _dual_mul(params["w_x"], u, backend)
        b_proj = _dual_mul(params["w_b"], u, backend)
        c_proj = _dual_mul(params["w_c"], u, backend)
        dt = _dual_poly_softplus(
            _dual_add(_dual_mul(params["w_dt"], u, backend), params["b_dt"], backend),
            backend,
        )
        gate = _dual_poly_silu(_dual_mul(params["w_z"], u, backend), backend)
        d_a = _dual_poly_exp(_dual_mul(dt, params["a"], backend), backend)
        state = _dual_add(
            _dual_mul(state, d_a, backend),
            _dual_mul(_dual_mul(dt, b_proj, backend), x_proj, backend),
            backend,
        )
        y = _dual_add(
            _dual_mul(state, c_proj, backend),
            _dual_mul(params["d_skip"], x_proj, backend),
            backend,
        )
        pred = _dual_add(
            _dual_mul(params["w_out"], _dual_mul(y, gate, backend), backend),
            params["b_out"],
            backend,
        )
    return pred


def _training_backend_from_config(config: FHEConfig | None) -> OpenFHECKKSBackend:
    cfg = FHEConfig(mode=2, force_simulation=True) if config is None else FHEConfig.from_any(config)
    cfg.require_training_enabled()
    return OpenFHECKKSBackend(cfg)


def _encrypted_loss_and_grads(
    params: Mapping[str, _DualScalar],
    sequence: Sequence[float],
    target: float,
    backend: OpenFHECKKSBackend,
) -> _DualScalar:
    pred = _toy_mamba2_forward_encrypted(params, sequence, backend)
    error = _dual_sub(pred, _encrypted_input(target, backend), backend)
    return _dual_mul_plain(_dual_mul(error, error, backend), 0.5, backend)


def train_client_assisted_fhe_toy_mamba2(
    cfg: ToyMamba2TrainConfig | None = None,
    *,
    initial_params: Mapping[str, float] | None = None,
    dataset: Sequence[tuple[Sequence[float], float]] | None = None,
    backend: OpenFHECKKSBackend | None = None,
    fhe_config: FHEConfig | None = None,
) -> ToyMamba2TrainingResult:
    cfg = ToyMamba2TrainConfig() if cfg is None else cfg
    cfg.validate()
    samples = _coerce_dataset(dataset)
    params = _coerce_initial_params(initial_params)
    backend = _training_backend_from_config(fhe_config) if backend is None else backend
    backend.config.require_training_enabled()
    losses: list[float] = []

    for step in range(cfg.steps):
        sequence, target = samples[step % len(samples)]
        dual_params = {
            name: _encrypted_variable(
                name,
                backend.encrypt_scalar(value),
                backend,
                plain_value=value,
            )
            for name, value in params.items()
        }
        loss = _encrypted_loss_and_grads(dual_params, sequence, target, backend)
        losses.append(backend.decrypt_scalar(loss.value))
        for name in TOY_MAMBA2_PARAMETER_NAMES:
            grad = backend.decrypt_scalar(loss.grads[name])
            params[name] -= cfg.lr * grad

    return ToyMamba2TrainingResult(
        mode="client_assisted_fhe",
        losses=losses,
        final_params=params,
    )


def train_fully_encrypted_toy_mamba2(
    cfg: ToyMamba2TrainConfig | None = None,
    *,
    initial_params: Mapping[str, float] | None = None,
    dataset: Sequence[tuple[Sequence[float], float]] | None = None,
    backend: OpenFHECKKSBackend | None = None,
    fhe_config: FHEConfig | None = None,
) -> ToyMamba2TrainingResult:
    cfg = ToyMamba2TrainConfig() if cfg is None else cfg
    cfg.validate()
    samples = _coerce_dataset(dataset)
    backend = _training_backend_from_config(fhe_config) if backend is None else backend
    backend.config.require_training_enabled()
    encrypted_params = {
        name: backend.encrypt_scalar(value)
        for name, value in _coerce_initial_params(initial_params).items()
    }
    losses: list[float] = []

    for step in range(cfg.steps):
        sequence, target = samples[step % len(samples)]
        dual_params = {
            name: _encrypted_variable(name, value, backend)
            for name, value in encrypted_params.items()
        }
        loss = _encrypted_loss_and_grads(dual_params, sequence, target, backend)
        losses.append(backend.decrypt_scalar(loss.value))
        for name in TOY_MAMBA2_PARAMETER_NAMES:
            step_grad = backend.mul_plain(loss.grads[name], cfg.lr)
            encrypted_params[name] = backend.sub(encrypted_params[name], step_grad)

    return ToyMamba2TrainingResult(
        mode="fully_encrypted_fhe",
        losses=losses,
        final_params={
            name: backend.decrypt_scalar(value)
            for name, value in encrypted_params.items()
        },
    )


def _max_abs_error(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    return max(abs(float(a[name]) - float(b[name])) for name in TOY_MAMBA2_PARAMETER_NAMES)


def _max_loss_abs_error(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def compare_toy_mamba2_training(
    cfg: ToyMamba2TrainConfig | None = None,
    *,
    initial_params: Mapping[str, float] | None = None,
    dataset: Sequence[tuple[Sequence[float], float]] | None = None,
    fhe_config: FHEConfig | None = None,
    atol: float = 1e-8,
) -> ToyMamba2TrainingComparison:
    cfg = ToyMamba2TrainConfig() if cfg is None else cfg
    cfg.validate()
    samples = _coerce_dataset(dataset)
    params = _coerce_initial_params(initial_params)
    fhe_config = FHEConfig(mode=2, force_simulation=True) if fhe_config is None else FHEConfig.from_any(fhe_config)
    fhe_config.require_training_enabled()

    plaintext = train_plaintext_toy_mamba2(cfg, initial_params=params, dataset=samples)
    client = train_client_assisted_fhe_toy_mamba2(
        cfg,
        initial_params=params,
        dataset=samples,
        fhe_config=fhe_config,
    )
    fully = train_fully_encrypted_toy_mamba2(
        cfg,
        initial_params=params,
        dataset=samples,
        fhe_config=fhe_config,
    )

    client_param_error = _max_abs_error(plaintext.final_params, client.final_params)
    fully_param_error = _max_abs_error(plaintext.final_params, fully.final_params)
    client_loss_error = _max_loss_abs_error(plaintext.losses, client.losses)
    fully_loss_error = _max_loss_abs_error(plaintext.losses, fully.losses)
    return ToyMamba2TrainingComparison(
        plaintext=plaintext,
        client_assisted_fhe=client,
        fully_encrypted_fhe=fully,
        max_client_param_abs_error=client_param_error,
        max_fully_param_abs_error=fully_param_error,
        max_client_loss_abs_error=client_loss_error,
        max_fully_loss_abs_error=fully_loss_error,
        passed=(
            client_param_error <= atol
            and fully_param_error <= atol
            and client_loss_error <= atol
            and fully_loss_error <= atol
        ),
    )
