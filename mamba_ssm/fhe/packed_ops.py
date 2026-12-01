from __future__ import annotations

from dataclasses import dataclass
from math import ceil, prod

import torch

from mamba_ssm.fhe.ckks_backend import CKKSArray, EncryptedTensor, OpenFHECKKSBackend


@dataclass
class PackedEncryptedTensor:
    chunks: list[CKKSArray]
    shape: tuple[int, ...]
    chunk_size: int
    logical_size: int

    def __post_init__(self) -> None:
        if self.logical_size != prod(self.shape):
            raise ValueError(f"logical_size={self.logical_size} does not match shape={self.shape}")
        expected_chunks = ceil(self.logical_size / self.chunk_size) if self.logical_size else 0
        if len(self.chunks) != expected_chunks:
            raise ValueError(f"{len(self.chunks)} chunks do not match expected {expected_chunks}")


def _slot_count(backend: OpenFHECKKSBackend) -> int:
    if backend.config.slot_count is None:
        raise ValueError("Packed operations require FHEConfig.slot_count")
    return int(backend.config.slot_count)


def _pad(values: torch.Tensor, size: int) -> torch.Tensor:
    values = values.detach().cpu().double().flatten()
    if values.numel() > size:
        raise ValueError(f"Cannot pad {values.numel()} values into size {size}")
    if values.numel() == size:
        return values
    return torch.cat([values, torch.zeros(size - values.numel(), dtype=torch.float64)])


def encrypt_packed_tensor(
    x: torch.Tensor,
    backend: OpenFHECKKSBackend,
    *,
    chunk_size: int | None = None,
) -> PackedEncryptedTensor:
    chunk_size = _slot_count(backend) if chunk_size is None else int(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    flat = x.detach().cpu().double().flatten()
    chunks = []
    for start in range(0, flat.numel(), chunk_size):
        chunks.append(backend.encrypt_tensor(_pad(flat[start : start + chunk_size], chunk_size)))
    return PackedEncryptedTensor(chunks, tuple(x.shape), chunk_size, int(flat.numel()))


def decrypt_packed_tensor(
    x: PackedEncryptedTensor,
    backend: OpenFHECKKSBackend,
) -> torch.Tensor:
    values = []
    for chunk in x.chunks:
        values.append(backend.decrypt_tensor(chunk, shape=(x.chunk_size,)))
    flat = torch.cat(values)[: x.logical_size] if values else torch.tensor([], dtype=torch.float64)
    return flat.reshape(x.shape)


def packed_add(
    a: PackedEncryptedTensor,
    b: PackedEncryptedTensor,
    backend: OpenFHECKKSBackend,
) -> PackedEncryptedTensor:
    if a.shape != b.shape or a.chunk_size != b.chunk_size or a.logical_size != b.logical_size:
        raise ValueError(f"Cannot add packed tensors with shapes/chunks {a.shape}/{a.chunk_size} and {b.shape}/{b.chunk_size}")
    return PackedEncryptedTensor(
        [backend.add(x, y) for x, y in zip(a.chunks, b.chunks)],
        a.shape,
        a.chunk_size,
        a.logical_size,
    )


def packed_affine_last_dim(
    x: PackedEncryptedTensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    backend: OpenFHECKKSBackend,
) -> PackedEncryptedTensor:
    if len(x.shape) == 0:
        raise ValueError("Expected a packed tensor with a feature dimension")
    dim = x.shape[-1]
    weight_flat = None if weight is None else weight.detach().cpu().double().flatten()
    bias_flat = None if bias is None else bias.detach().cpu().double().flatten()
    if weight_flat is not None and weight_flat.numel() != dim:
        raise ValueError(f"weight has {weight_flat.numel()} entries, expected {dim}")
    if bias_flat is not None and bias_flat.numel() != dim:
        raise ValueError(f"bias has {bias_flat.numel()} entries, expected {dim}")

    chunks = []
    for chunk_idx, chunk in enumerate(x.chunks):
        chunk_start = chunk_idx * x.chunk_size
        coeffs = torch.ones(x.chunk_size, dtype=torch.float64)
        offsets = torch.zeros(x.chunk_size, dtype=torch.float64)
        for slot in range(x.chunk_size):
            flat_idx = chunk_start + slot
            if flat_idx >= x.logical_size:
                coeffs[slot] = 0.0
                continue
            feature_idx = flat_idx % dim
            if weight_flat is not None:
                coeffs[slot] = weight_flat[feature_idx]
            if bias_flat is not None:
                offsets[slot] = bias_flat[feature_idx]
        out = backend.mul_plain(chunk, coeffs)
        out = backend.add_plain(out, offsets)
        chunks.append(out)
    return PackedEncryptedTensor(chunks, x.shape, x.chunk_size, x.logical_size)


def packed_last_tokens(
    x: PackedEncryptedTensor,
    num_last_tokens: int,
    backend: OpenFHECKKSBackend,
) -> PackedEncryptedTensor:
    if num_last_tokens <= 0:
        return x
    if len(x.shape) != 2:
        raise ValueError(f"Expected packed shape (seqlen, dim), got {x.shape}")
    seqlen, dim = x.shape
    if num_last_tokens > seqlen:
        raise ValueError(f"Requested {num_last_tokens} tokens from sequence length {seqlen}")
    start = (seqlen - num_last_tokens) * dim
    return packed_select(
        x,
        list(range(start, seqlen * dim)),
        backend,
        shape=(num_last_tokens, dim),
        output_chunk_size=x.chunk_size,
    )


def packed_dot_plain(
    x: PackedEncryptedTensor,
    weight: torch.Tensor,
    backend: OpenFHECKKSBackend,
) -> CKKSArray:
    weight = weight.detach().cpu().double().flatten()
    if weight.numel() != x.logical_size:
        raise ValueError(f"weight has {weight.numel()} entries, expected {x.logical_size}")
    acc = None
    for chunk_idx, chunk in enumerate(x.chunks):
        start = chunk_idx * x.chunk_size
        stop = min(start + x.chunk_size, x.logical_size)
        weight_chunk = _pad(weight[start:stop], x.chunk_size)
        partial = backend.inner_product_plain(chunk, weight_chunk, length=x.chunk_size)
        acc = partial if acc is None else backend.add(acc, partial)
    return acc if acc is not None else backend.encrypt_scalar(0.0)


def packed_linear(
    x: PackedEncryptedTensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    backend: OpenFHECKKSBackend,
    *,
    max_output_features: int | None = None,
) -> EncryptedTensor:
    if len(x.shape) != 1:
        raise ValueError(f"packed_linear currently expects a 1D input vector, got {x.shape}")
    weight = weight.detach().cpu().double()
    if weight.shape[-1] != x.logical_size:
        raise ValueError(f"Linear expected {weight.shape[-1]} features, got {x.logical_size}")
    out_features = weight.shape[0]
    if max_output_features is not None:
        out_features = min(out_features, int(max_output_features))
    values = []
    for out_idx in range(out_features):
        value = packed_dot_plain(x, weight[out_idx], backend)
        if bias is not None:
            value = backend.add_plain(value, float(bias.detach().cpu().flatten()[out_idx]))
        values.append(value)
    return EncryptedTensor(values, (out_features,))


def _first_slot_mask(size: int) -> torch.Tensor:
    mask = torch.zeros(size, dtype=torch.float64)
    mask[0] = 1.0
    return mask


def _slot_mask(slot: int, size: int) -> torch.Tensor:
    if slot < 0 or slot >= size:
        raise ValueError(f"slot {slot} outside chunk size {size}")
    mask = torch.zeros(size, dtype=torch.float64)
    mask[slot] = 1.0
    return mask


def _pack_scalar_to_slot(
    value: CKKSArray,
    slot: int,
    chunk_size: int,
    backend: OpenFHECKKSBackend,
) -> CKKSArray:
    if slot < 0 or slot >= chunk_size:
        raise ValueError(f"slot {slot} outside chunk size {chunk_size}")
    mask_size = chunk_size
    if backend.is_simulated and isinstance(value.values, torch.Tensor):
        mask_size = max(mask_size, int(value.values.detach().cpu().flatten().numel()))
    masked = backend.mul_plain(value, _first_slot_mask(mask_size))
    return backend.rotate(masked, -slot) if slot else masked


def _move_packed_slot(
    x: PackedEncryptedTensor,
    source_flat_idx: int,
    dest_slot: int,
    backend: OpenFHECKKSBackend,
) -> CKKSArray:
    if source_flat_idx < 0 or source_flat_idx >= x.logical_size:
        raise IndexError(source_flat_idx)
    source_chunk = source_flat_idx // x.chunk_size
    source_slot = source_flat_idx % x.chunk_size
    masked = backend.mul_plain(x.chunks[source_chunk], _slot_mask(source_slot, x.chunk_size))
    rotation = source_slot - dest_slot
    return backend.rotate(masked, rotation) if rotation else masked


def packed_linear_to_packed(
    x: PackedEncryptedTensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    backend: OpenFHECKKSBackend,
    *,
    max_output_features: int | None = None,
    output_chunk_size: int | None = None,
) -> PackedEncryptedTensor:
    if len(x.shape) != 1:
        raise ValueError(f"packed_linear_to_packed expects a 1D input vector, got {x.shape}")
    output_chunk_size = _slot_count(backend) if output_chunk_size is None else int(output_chunk_size)
    if output_chunk_size < 1:
        raise ValueError("output_chunk_size must be positive")
    weight = weight.detach().cpu().double()
    if weight.shape[-1] != x.logical_size:
        raise ValueError(f"Linear expected {weight.shape[-1]} features, got {x.logical_size}")
    out_features = weight.shape[0]
    if max_output_features is not None:
        out_features = min(out_features, int(max_output_features))
    bias_flat = None if bias is None else bias.detach().cpu().double().flatten()

    chunks = []
    for chunk_start in range(0, out_features, output_chunk_size):
        chunk_end = min(chunk_start + output_chunk_size, out_features)
        acc = None
        for out_idx in range(chunk_start, chunk_end):
            dot = packed_dot_plain(x, weight[out_idx], backend)
            packed = _pack_scalar_to_slot(dot, out_idx - chunk_start, output_chunk_size, backend)
            acc = packed if acc is None else backend.add(acc, packed)
        if acc is None:
            acc = backend.encrypt_tensor(torch.zeros(output_chunk_size, dtype=torch.float64))
        if bias_flat is not None:
            bias_chunk = _pad(bias_flat[chunk_start:chunk_end], output_chunk_size)
            acc = backend.add_plain(acc, bias_chunk)
        chunks.append(acc)
    return PackedEncryptedTensor(chunks, (out_features,), output_chunk_size, out_features)


def packed_get(
    x: PackedEncryptedTensor,
    flat_index: int,
    backend: OpenFHECKKSBackend,
) -> CKKSArray:
    return _move_packed_slot(x, int(flat_index), 0, backend)


def pack_encrypted_scalars(
    values: list[CKKSArray],
    backend: OpenFHECKKSBackend,
    *,
    shape: tuple[int, ...],
    output_chunk_size: int | None = None,
) -> PackedEncryptedTensor:
    logical_size = int(prod(shape))
    if logical_size != len(values):
        raise ValueError(f"shape {shape} does not match {len(values)} encrypted scalars")
    output_chunk_size = _slot_count(backend) if output_chunk_size is None else int(output_chunk_size)
    if output_chunk_size < 1:
        raise ValueError("output_chunk_size must be positive")

    chunks = []
    for chunk_start in range(0, logical_size, output_chunk_size):
        chunk_end = min(chunk_start + output_chunk_size, logical_size)
        acc = None
        for dest_flat in range(chunk_start, chunk_end):
            packed = _pack_scalar_to_slot(
                values[dest_flat],
                dest_flat - chunk_start,
                output_chunk_size,
                backend,
            )
            acc = packed if acc is None else backend.add(acc, packed)
        if acc is None:
            acc = backend.encrypt_tensor(torch.zeros(output_chunk_size, dtype=torch.float64))
        chunks.append(acc)
    return PackedEncryptedTensor(chunks, shape, output_chunk_size, logical_size)


def packed_rowwise_linear_to_packed(
    x: PackedEncryptedTensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    backend: OpenFHECKKSBackend,
    *,
    max_output_features: int | None = None,
    output_chunk_size: int | None = None,
) -> PackedEncryptedTensor:
    if len(x.shape) != 2:
        raise ValueError(f"packed_rowwise_linear_to_packed expects shape (rows, features), got {x.shape}")
    rows, in_features = x.shape
    output_chunk_size = x.chunk_size if output_chunk_size is None else int(output_chunk_size)
    if output_chunk_size < 1:
        raise ValueError("output_chunk_size must be positive")
    if output_chunk_size > x.chunk_size:
        raise ValueError("output_chunk_size cannot exceed the source chunk_size")
    weight = weight.detach().cpu().double()
    if weight.shape[-1] != in_features:
        raise ValueError(f"Linear expected {weight.shape[-1]} features, got {in_features}")
    out_features = weight.shape[0]
    if max_output_features is not None:
        out_features = min(out_features, int(max_output_features))
    bias_flat = None if bias is None else bias.detach().cpu().double().flatten()
    if bias_flat is not None and bias_flat.numel() < out_features:
        raise ValueError(f"bias has {bias_flat.numel()} entries, expected at least {out_features}")

    if rows == 1:
        linear = packed_linear_to_packed(
            packed_reshape(x, (in_features,)),
            weight,
            bias,
            backend,
            max_output_features=out_features,
            output_chunk_size=output_chunk_size,
        )
        return packed_reshape(linear, (1, linear.shape[0]))

    logical_size = rows * out_features
    chunks = []
    for chunk_start in range(0, logical_size, output_chunk_size):
        chunk_end = min(chunk_start + output_chunk_size, logical_size)
        acc = None
        bias_values = torch.zeros(output_chunk_size, dtype=torch.float64)
        for out_flat in range(chunk_start, chunk_end):
            dest_slot = out_flat - chunk_start
            row = out_flat // out_features
            out_idx = out_flat % out_features
            if bias_flat is not None:
                bias_values[dest_slot] = bias_flat[out_idx]
            for in_idx in range(in_features):
                coeff = float(weight[out_idx, in_idx])
                if coeff == 0.0:
                    continue
                src_flat = row * in_features + in_idx
                term = _move_packed_slot(x, src_flat, dest_slot, backend)
                term = backend.mul_plain(term, coeff)
                acc = term if acc is None else backend.add(acc, term)
        if acc is None:
            acc = backend.encrypt_tensor(torch.zeros(output_chunk_size, dtype=torch.float64))
        if bias_flat is not None:
            acc = backend.add_plain(acc, bias_values)
        chunks.append(acc)
    return PackedEncryptedTensor(chunks, (rows, out_features), output_chunk_size, logical_size)


def packed_select(
    x: PackedEncryptedTensor,
    flat_indices: list[int] | torch.Tensor,
    backend: OpenFHECKKSBackend,
    *,
    shape: tuple[int, ...] | None = None,
    output_chunk_size: int | None = None,
) -> PackedEncryptedTensor:
    if isinstance(flat_indices, torch.Tensor):
        flat_indices = [int(idx) for idx in flat_indices.detach().cpu().flatten()]
    else:
        flat_indices = [int(idx) for idx in flat_indices]
    output_chunk_size = x.chunk_size if output_chunk_size is None else int(output_chunk_size)
    if output_chunk_size < 1:
        raise ValueError("output_chunk_size must be positive")
    if shape is None:
        shape = (len(flat_indices),)
    if prod(shape) != len(flat_indices):
        raise ValueError(f"shape {shape} does not match {len(flat_indices)} indices")

    chunks = []
    for chunk_start in range(0, len(flat_indices), output_chunk_size):
        chunk_end = min(chunk_start + output_chunk_size, len(flat_indices))
        acc = None
        for dest_flat in range(chunk_start, chunk_end):
            moved = _move_packed_slot(
                x,
                flat_indices[dest_flat],
                dest_flat - chunk_start,
                backend,
            )
            acc = moved if acc is None else backend.add(acc, moved)
        if acc is None:
            acc = backend.encrypt_tensor(torch.zeros(output_chunk_size, dtype=torch.float64))
        chunks.append(acc)
    return PackedEncryptedTensor(chunks, shape, output_chunk_size, len(flat_indices))


def packed_slice(
    x: PackedEncryptedTensor,
    start: int,
    length: int,
    backend: OpenFHECKKSBackend,
    *,
    output_chunk_size: int | None = None,
) -> PackedEncryptedTensor:
    if start < 0 or length < 0 or start + length > x.logical_size:
        raise ValueError(f"Invalid packed slice start={start}, length={length}, size={x.logical_size}")
    return packed_select(
        x,
        list(range(start, start + length)),
        backend,
        output_chunk_size=output_chunk_size,
    )


def packed_reshape(x: PackedEncryptedTensor, shape: tuple[int, ...]) -> PackedEncryptedTensor:
    if prod(shape) != x.logical_size:
        raise ValueError(f"Cannot reshape logical size {x.logical_size} to {shape}")
    return PackedEncryptedTensor(x.chunks, shape, x.chunk_size, x.logical_size)


def packed_poly_silu(
    x: PackedEncryptedTensor,
    backend: OpenFHECKKSBackend,
) -> PackedEncryptedTensor:
    chunks = []
    for chunk in x.chunks:
        chunks.append(
            backend.add(
                backend.mul_plain(chunk, 0.5),
                backend.mul_plain(backend.square(chunk), 0.25),
            )
        )
    return PackedEncryptedTensor(chunks, x.shape, x.chunk_size, x.logical_size)


def packed_depthwise_causal_conv1d(
    x: PackedEncryptedTensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    backend: OpenFHECKKSBackend,
    *,
    apply_silu: bool = False,
) -> PackedEncryptedTensor:
    if len(x.shape) != 2:
        raise ValueError(f"packed_depthwise_causal_conv1d expects shape (seqlen, channels), got {x.shape}")
    seqlen, channels = x.shape
    weight = weight.detach().cpu().double()
    if weight.shape[0] != channels or weight.shape[1] != 1:
        raise ValueError(f"Expected depthwise weight shape ({channels}, 1, kernel), got {tuple(weight.shape)}")
    kernel_size = weight.shape[2]
    left_pad = kernel_size - 1
    bias_flat = None if bias is None else bias.detach().cpu().double().flatten()
    if bias_flat is not None and bias_flat.numel() != channels:
        raise ValueError(f"bias has {bias_flat.numel()} entries, expected {channels}")

    chunks = []
    for chunk_start in range(0, x.logical_size, x.chunk_size):
        chunk_end = min(chunk_start + x.chunk_size, x.logical_size)
        acc = None
        bias_values = torch.zeros(x.chunk_size, dtype=torch.float64)
        for out_flat in range(chunk_start, chunk_end):
            dest_slot = out_flat - chunk_start
            t = out_flat // channels
            channel = out_flat % channels
            if bias_flat is not None:
                bias_values[dest_slot] = bias_flat[channel]
            for k in range(kernel_size):
                src_t = t + k - left_pad
                if src_t < 0 or src_t >= seqlen:
                    continue
                coeff = float(weight[channel, 0, k])
                if coeff == 0.0:
                    continue
                src_flat = src_t * channels + channel
                term = _move_packed_slot(x, src_flat, dest_slot, backend)
                term = backend.mul_plain(term, coeff)
                acc = term if acc is None else backend.add(acc, term)
        if acc is None:
            acc = backend.encrypt_tensor(torch.zeros(x.chunk_size, dtype=torch.float64))
        if bias_flat is not None:
            acc = backend.add_plain(acc, bias_values)
        chunks.append(acc)
    out = PackedEncryptedTensor(chunks, x.shape, x.chunk_size, x.logical_size)
    return packed_poly_silu(out, backend) if apply_silu else out
