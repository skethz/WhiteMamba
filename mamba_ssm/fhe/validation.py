from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Iterable

import torch
from torch import nn

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.packed_ops import decrypt_packed_tensor
from mamba_ssm.fhe.plaintext_reference import FHEMamba1, FHEMamba2, FHEMamba3, FHEWeightlessMamba


@dataclass
class EncryptedValidationResult:
    module_name: str
    shape: tuple[int, ...]
    max_abs_error: float
    mean_abs_error: float
    rtol: float
    atol: float
    passed: bool
    simulated: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class PackedEncryptedLogitsValidationResult:
    input_ids: list[list[int]]
    encrypted_shape: tuple[int, ...]
    plaintext_shape: tuple[int, ...]
    max_abs_error: float
    mean_abs_error: float
    rtol: float
    atol: float
    passed: bool
    simulated: bool
    elapsed_seconds: float
    top_indices: list[int]
    top_values: list[float]
    privacy_boundary: str = "hidden_embeddings"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class PackedFHECostEstimate:
    seq_len: int
    num_last_tokens: int
    layer_count: int
    d_model: int
    output_features: int
    mixer_input_dot_products: int
    lm_head_dot_products: int
    recurrence_state_terms: int
    conv_channel_terms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def estimate_packed_fhe_cost(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    num_last_tokens: int = 1,
    max_output_features: int | None = None,
) -> PackedFHECostEstimate:
    input_ids = _normalize_input_ids(input_ids)
    seq_len = int(input_ids.shape[1])
    if num_last_tokens <= 0:
        output_tokens = seq_len
    else:
        output_tokens = min(int(num_last_tokens), seq_len)
    output_features = int(model.lm_head.weight.shape[0])
    if max_output_features is not None:
        output_features = min(output_features, int(max_output_features))

    mixer_input_dot_products = 0
    recurrence_state_terms = 0
    conv_channel_terms = 0
    for layer in model.backbone.layers:
        mixer = getattr(layer, "mixer", None)
        if isinstance(mixer, FHEMamba2):
            d_in_proj = int(mixer.in_proj.weight.shape[0])
            mixer_input_dot_products += seq_len * d_in_proj
            recurrence_state_terms += seq_len * mixer.nheads * mixer.headdim * mixer.d_state
            conv_channel_terms += seq_len * (mixer.d_ssm + 2 * mixer.ngroups * mixer.d_state) * mixer.d_conv
        elif isinstance(mixer, FHEMamba3):
            d_in_proj = int(mixer.in_proj.weight.shape[0])
            mixer_input_dot_products += seq_len * d_in_proj
            recurrence_state_terms += seq_len * mixer.mimo_rank * mixer.nheads * mixer.headdim * mixer.d_state
        elif isinstance(mixer, FHEWeightlessMamba):
            recurrence_state_terms += seq_len * mixer.d_model * mixer.d_state
            conv_channel_terms += seq_len * mixer.d_model * mixer.d_conv

    return PackedFHECostEstimate(
        seq_len=seq_len,
        num_last_tokens=output_tokens,
        layer_count=len(model.backbone.layers),
        d_model=int(model.config.d_model),
        output_features=output_features,
        mixer_input_dot_products=mixer_input_dot_products,
        lm_head_dot_products=output_tokens * output_features,
        recurrence_state_terms=recurrence_state_terms,
        conv_channel_terms=conv_channel_terms,
    )


def validate_mamba1_encrypted_forward(
    module: FHEMamba1,
    hidden_states: torch.Tensor,
    backend: OpenFHECKKSBackend,
    *,
    module_name: str = "mixer",
    rtol: float = 2e-3,
    atol: float = 2e-3,
) -> EncryptedValidationResult:
    module = module.cpu().double().eval()
    hidden_states = hidden_states.detach().cpu().double()
    with torch.no_grad():
        plain = module(hidden_states).detach().cpu().double()
        encrypted = module.forward_encrypted(hidden_states, backend)
        decrypted = backend.decrypt_tensor_scalarwise(encrypted).detach().cpu().double()
    error = (decrypted - plain).abs()
    return EncryptedValidationResult(
        module_name=module_name,
        shape=tuple(hidden_states.shape),
        max_abs_error=float(error.max().item()),
        mean_abs_error=float(error.mean().item()),
        rtol=rtol,
        atol=atol,
        passed=bool(torch.allclose(decrypted, plain, rtol=rtol, atol=atol)),
        simulated=backend.is_simulated,
    )


def _normalize_input_ids(input_ids: torch.Tensor) -> torch.Tensor:
    input_ids = input_ids.detach().cpu().long()
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.ndim != 2:
        raise ValueError(f"Expected input_ids shape (batch, seq_len), got {tuple(input_ids.shape)}")
    if input_ids.shape[0] != 1:
        raise ValueError("Packed encrypted logits validation currently supports batch size 1")
    if input_ids.shape[1] < 1:
        raise ValueError("input_ids must contain at least one token")
    return input_ids


def validate_packed_encrypted_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    backend: OpenFHECKKSBackend,
    *,
    num_last_tokens: int = 1,
    max_output_features: int | None = None,
    rtol: float = 2e-3,
    atol: float = 2e-3,
    top_k: int = 5,
) -> PackedEncryptedLogitsValidationResult:
    if num_last_tokens < 0:
        raise ValueError("num_last_tokens must be non-negative")
    input_ids = _normalize_input_ids(input_ids)
    model = model.cpu().double().eval()
    with torch.no_grad():
        hidden = model.embed_input_ids_for_encryption(input_ids).detach().cpu().double().squeeze(0)
        plain = model(input_ids, num_last_tokens=num_last_tokens).logits.detach().cpu().double().squeeze(0)
        if max_output_features is not None:
            plain = plain[:, : int(max_output_features)]

    start = time.perf_counter()
    encrypted = model.forward_packed_encrypted_hidden(
        hidden,
        backend,
        num_last_tokens=num_last_tokens,
        max_output_features=max_output_features,
    )
    elapsed = time.perf_counter() - start
    decrypted = decrypt_packed_tensor(encrypted, backend).detach().cpu().double()
    error = (decrypted - plain).abs()
    last_row = decrypted.reshape(-1, decrypted.shape[-1])[-1]
    top_k = min(int(top_k), last_row.numel())
    if top_k > 0:
        top_values, top_indices = torch.topk(last_row, top_k)
        top_indices_list = top_indices.tolist()
        top_values_list = [float(value) for value in top_values]
    else:
        top_indices_list = []
        top_values_list = []
    return PackedEncryptedLogitsValidationResult(
        input_ids=input_ids.tolist(),
        encrypted_shape=tuple(encrypted.shape),
        plaintext_shape=tuple(plain.shape),
        max_abs_error=float(error.max().item()),
        mean_abs_error=float(error.mean().item()),
        rtol=rtol,
        atol=atol,
        passed=bool(torch.allclose(decrypted, plain, rtol=rtol, atol=atol)),
        simulated=backend.is_simulated,
        elapsed_seconds=elapsed,
        top_indices=top_indices_list,
        top_values=top_values_list,
    )


def find_mamba1_mixers(model: nn.Module) -> list[tuple[str, FHEMamba1]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, FHEMamba1)
    ]


def make_hidden_validation_sample(
    *,
    d_model: int,
    batch_size: int = 1,
    seq_len: int = 1,
    scale: float = 0.05,
    seed: int = 0,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return scale * torch.randn(batch_size, seq_len, d_model, generator=generator, dtype=torch.float64)


def validate_model_mamba1_mixers(
    model: nn.Module,
    *,
    fhe_cfg: FHEConfig | dict | None = None,
    batch_size: int = 1,
    seq_len: int = 1,
    sample_scale: float = 0.05,
    seed: int = 0,
    rtol: float = 2e-3,
    atol: float = 2e-3,
    max_d_model: int | None = 8,
) -> list[EncryptedValidationResult]:
    mixers = find_mamba1_mixers(model)
    if not mixers:
        raise ValueError("No FHEMamba1 mixers found; encrypted validation currently supports FHEMamba1 only")

    model_config = getattr(model, "config", None)
    model_fhe_cfg = getattr(model_config, "fhe_cfg", None)
    cfg = FHEConfig.from_any(fhe_cfg or model_fhe_cfg or {"enabled": True})
    if not cfg.enabled:
        cfg.enabled = True
    backend = OpenFHECKKSBackend(cfg)
    results = []
    for index, (name, mixer) in enumerate(mixers):
        if max_d_model is not None and mixer.d_model > max_d_model:
            raise ValueError(
                f"{name} has d_model={mixer.d_model}, above max_d_model={max_d_model}. "
                "Raise max_d_model only for small controlled encrypted validation runs."
            )
        sample = make_hidden_validation_sample(
            d_model=mixer.d_model,
            batch_size=batch_size,
            seq_len=seq_len,
            scale=sample_scale,
            seed=seed + index,
        )
        results.append(
            validate_mamba1_encrypted_forward(
                mixer,
                sample,
                backend,
                module_name=name,
                rtol=rtol,
                atol=atol,
            )
        )
    return results


def results_passed(results: Iterable[EncryptedValidationResult | PackedEncryptedLogitsValidationResult]) -> bool:
    return all(item.passed for item in results)
