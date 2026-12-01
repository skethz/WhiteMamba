from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from mamba_ssm.fhe.ckks_backend import CKKSArray, EncryptedTensor, OpenFHECKKSBackend


def plain_float(value) -> float:
    if value is None:
        return 0.0
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def enc_zero(backend: OpenFHECKKSBackend) -> CKKSArray:
    return backend.encrypt_scalar(0.0)


def enc_poly_silu(x: CKKSArray, backend: OpenFHECKKSBackend) -> CKKSArray:
    return backend.add(backend.mul_plain(x, 0.5), backend.mul_plain(backend.square(x), 0.25))


def enc_poly_sigmoid(x: CKKSArray, backend: OpenFHECKKSBackend) -> CKKSArray:
    return backend.add_plain(backend.mul_plain(x, 0.25), 0.5)


def enc_poly_softplus(x: CKKSArray, backend: OpenFHECKKSBackend) -> CKKSArray:
    y = backend.add_plain(backend.mul_plain(x, 0.5), 0.6931471805599453)
    return backend.add(y, backend.mul_plain(backend.square(x), 0.125))


def enc_poly_exp(x: CKKSArray, backend: OpenFHECKKSBackend) -> CKKSArray:
    y = backend.add_plain(x, 1.0)
    return backend.add(y, backend.mul_plain(backend.square(x), 0.5))


def enc_linear(
    inputs: list[CKKSArray],
    weight: torch.Tensor,
    bias,
    backend: OpenFHECKKSBackend,
) -> CKKSArray:
    acc = None
    for value, coeff in zip(inputs, weight):
        coeff = plain_float(coeff)
        if coeff == 0.0:
            continue
        term = backend.mul_plain(value, coeff)
        acc = term if acc is None else backend.add(acc, term)
    if acc is None:
        acc = enc_zero(backend)
    if bias is not None:
        acc = backend.add_plain(acc, plain_float(bias))
    return acc


def encrypted_add_tensors(
    a: EncryptedTensor,
    b: EncryptedTensor,
    backend: OpenFHECKKSBackend,
) -> EncryptedTensor:
    if a.shape != b.shape:
        raise ValueError(f"Cannot add encrypted tensors with shapes {a.shape} and {b.shape}")
    return EncryptedTensor([backend.add(x, y) for x, y in zip(a.values, b.values)], a.shape)


def encrypted_affine_norm(
    x: EncryptedTensor,
    norm: nn.Module,
    backend: OpenFHECKKSBackend,
) -> EncryptedTensor:
    if len(x.shape) == 0:
        raise ValueError("Expected a tensor with a feature dimension")
    dim = x.shape[-1]
    weight = getattr(norm, "weight", None)
    bias = getattr(norm, "bias", None)
    values = []
    for flat_idx, value in enumerate(x.values):
        feature_idx = flat_idx % dim
        out = value
        if weight is not None:
            out = backend.mul_plain(out, plain_float(weight[feature_idx]))
        if bias is not None:
            out = backend.add_plain(out, plain_float(bias[feature_idx]))
        values.append(out)
    return EncryptedTensor(values, x.shape)


def encrypted_linear_last_dim(
    x: EncryptedTensor,
    weight: torch.Tensor,
    bias,
    backend: OpenFHECKKSBackend,
    *,
    max_output_features: int | None = None,
) -> EncryptedTensor:
    if len(x.shape) == 0:
        raise ValueError("Expected a tensor with a feature dimension")
    in_features = x.shape[-1]
    if weight.shape[-1] != in_features:
        raise ValueError(f"Linear expected {weight.shape[-1]} input features, got {in_features}")
    out_features = weight.shape[0]
    if max_output_features is not None:
        out_features = min(out_features, max_output_features)
    prefix_shape = x.shape[:-1]
    rows = int(torch.tensor(prefix_shape).prod().item()) if prefix_shape else 1
    values = []
    for row in range(rows):
        start = row * in_features
        inputs = x.values[start : start + in_features]
        for out_idx in range(out_features):
            out_bias = None if bias is None else bias[out_idx]
            values.append(enc_linear(inputs, weight[out_idx], out_bias, backend))
    return EncryptedTensor(values, (*prefix_shape, out_features))


def encrypted_last_tokens(x: EncryptedTensor, num_last_tokens: int) -> EncryptedTensor:
    if num_last_tokens <= 0:
        return x
    if len(x.shape) != 3:
        raise ValueError(f"Expected (batch, seqlen, dim), got {x.shape}")
    batch, seqlen, dim = x.shape
    if num_last_tokens > seqlen:
        raise ValueError(f"Requested {num_last_tokens} tokens from sequence length {seqlen}")
    values = []
    for b in range(batch):
        for t in range(seqlen - num_last_tokens, seqlen):
            for d in range(dim):
                values.append(x.get(b, t, d))
    return EncryptedTensor(values, (batch, num_last_tokens, dim))


def decrypt_encrypted_tensor(
    x: EncryptedTensor,
    backend: OpenFHECKKSBackend,
    shape: Iterable[int] | None = None,
) -> torch.Tensor:
    out = backend.decrypt_tensor_scalarwise(x)
    return out.reshape(tuple(shape)) if shape is not None else out
