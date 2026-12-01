import pytest
import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.packed_ops import (
    decrypt_packed_tensor,
    encrypt_packed_tensor,
    pack_encrypted_scalars,
    packed_depthwise_causal_conv1d,
    packed_dot_plain,
    packed_get,
    packed_linear,
    packed_linear_to_packed,
    packed_poly_silu,
    packed_reshape,
    packed_rowwise_linear_to_packed,
    packed_select,
    packed_slice,
)


def _backend(*, real=False):
    return OpenFHECKKSBackend(
        FHEConfig(
            enabled=True,
            multiplicative_depth_budget=6,
            scale_bits=40,
            slot_count=8,
            simulate_when_openfhe_missing=not real,
            force_simulation=not real,
        )
    )


def test_packed_encrypt_decrypt_round_trip_simulated():
    backend = _backend()
    x = torch.arange(10, dtype=torch.float64) / 10

    encrypted = encrypt_packed_tensor(x, backend)
    decrypted = decrypt_packed_tensor(encrypted, backend)

    assert encrypted.chunk_size == 8
    assert len(encrypted.chunks) == 2
    assert torch.allclose(decrypted, x)


def test_packed_dot_and_linear_match_torch_simulated():
    backend = _backend()
    x = torch.tensor([0.1, -0.2, 0.3, 0.4, -0.5], dtype=torch.float64)
    weight = torch.tensor(
        [
            [0.2, -0.1, 0.3, 0.4, 0.5],
            [-0.3, 0.2, 0.1, -0.2, 0.4],
            [0.0, 0.1, -0.1, 0.2, -0.2],
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.01, -0.02, 0.03], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend)
    dot = backend.decrypt_scalar(packed_dot_plain(encrypted, weight[0], backend))
    linear = backend.decrypt_tensor_scalarwise(packed_linear(encrypted, weight, bias, backend))

    assert torch.allclose(torch.tensor(dot, dtype=torch.float64), torch.dot(x, weight[0]))
    assert torch.allclose(linear, weight @ x + bias)


def test_packed_select_slice_and_reshape_simulated():
    backend = _backend()
    x = torch.arange(12, dtype=torch.float64).reshape(3, 4) / 10
    encrypted = encrypt_packed_tensor(x, backend, chunk_size=5)

    selected = decrypt_packed_tensor(
        packed_select(encrypted, [0, 5, 11, 3], backend, shape=(2, 2), output_chunk_size=3),
        backend,
    )
    sliced = decrypt_packed_tensor(packed_slice(encrypted, 4, 5, backend, output_chunk_size=4), backend)
    reshaped = decrypt_packed_tensor(packed_reshape(encrypted, (2, 6)), backend)

    assert torch.allclose(selected, x.flatten()[[0, 5, 11, 3]].reshape(2, 2))
    assert torch.allclose(sliced, x.flatten()[4:9])
    assert torch.allclose(reshaped, x.reshape(2, 6))


def test_packed_linear_to_packed_match_torch_simulated():
    backend = _backend()
    x = torch.tensor([0.1, -0.2, 0.3, 0.4, -0.5], dtype=torch.float64)
    weight = torch.tensor(
        [
            [0.2, -0.1, 0.3, 0.4, 0.5],
            [-0.3, 0.2, 0.1, -0.2, 0.4],
            [0.0, 0.1, -0.1, 0.2, -0.2],
            [0.5, 0.4, -0.3, 0.2, -0.1],
            [-0.2, 0.0, 0.2, 0.1, 0.3],
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.01, -0.02, 0.03, 0.04, -0.05], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend)
    packed = packed_linear_to_packed(
        encrypted,
        weight,
        bias,
        backend,
        output_chunk_size=3,
    )
    linear = decrypt_packed_tensor(packed, backend)

    assert packed.shape == (5,)
    assert packed.chunk_size == 3
    assert len(packed.chunks) == 2
    assert torch.allclose(linear, weight @ x + bias)


def test_pack_encrypted_scalars_and_rowwise_linear_match_torch_simulated():
    backend = _backend()
    x = torch.tensor([[0.1, -0.2, 0.3], [0.4, -0.5, 0.6]], dtype=torch.float64)
    weight = torch.tensor(
        [
            [0.2, -0.1, 0.3],
            [-0.3, 0.2, 0.1],
            [0.4, 0.0, -0.2],
            [0.1, 0.3, 0.2],
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.01, -0.02, 0.03, -0.04], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend)
    repacked = pack_encrypted_scalars(
        [packed_get(encrypted, idx, backend) for idx in range(x.numel())],
        backend,
        shape=tuple(x.shape),
    )
    rowwise = packed_rowwise_linear_to_packed(repacked, weight, bias, backend)
    decrypted = decrypt_packed_tensor(rowwise, backend)

    assert torch.allclose(decrypt_packed_tensor(repacked, backend), x)
    assert torch.allclose(decrypted, x @ weight.T + bias)


def test_packed_rowwise_linear_single_row_uses_packed_linear_shape_simulated():
    backend = _backend()
    x = torch.tensor([[0.1, -0.2, 0.3]], dtype=torch.float64)
    weight = torch.tensor(
        [
            [0.2, -0.1, 0.3],
            [-0.3, 0.2, 0.1],
            [0.4, 0.0, -0.2],
            [0.1, 0.3, 0.2],
            [-0.2, 0.2, 0.5],
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.01, -0.02, 0.03, -0.04, 0.05], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend, chunk_size=4)
    rowwise = packed_rowwise_linear_to_packed(encrypted, weight, bias, backend, output_chunk_size=3)
    decrypted = decrypt_packed_tensor(rowwise, backend)

    assert rowwise.shape == (1, 5)
    assert rowwise.chunk_size == 3
    assert torch.allclose(decrypted, x @ weight.T + bias)


def test_packed_linear_real_openfhe_matches_torch():
    try:
        import openfhe  # noqa: F401
    except Exception as exc:
        pytest.skip(f"OpenFHE Python bindings unavailable: {exc}")
    backend = _backend(real=True)
    x = torch.tensor([0.1, -0.2, 0.3, 0.4], dtype=torch.float64)
    weight = torch.tensor(
        [
            [0.2, -0.1, 0.3, 0.4],
            [-0.3, 0.2, 0.1, -0.2],
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.01, -0.02], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend)
    linear = backend.decrypt_tensor_scalarwise(packed_linear(encrypted, weight, bias, backend))

    assert torch.allclose(linear, weight @ x + bias, rtol=1e-4, atol=1e-4)


def test_packed_linear_to_packed_real_openfhe_matches_torch():
    try:
        import openfhe  # noqa: F401
    except Exception as exc:
        pytest.skip(f"OpenFHE Python bindings unavailable: {exc}")
    backend = _backend(real=True)
    x = torch.tensor([0.1, -0.2, 0.3, 0.4], dtype=torch.float64)
    weight = torch.tensor(
        [
            [0.2, -0.1, 0.3, 0.4],
            [-0.3, 0.2, 0.1, -0.2],
            [0.1, 0.1, -0.1, 0.2],
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.01, -0.02, 0.03], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend)
    packed = packed_linear_to_packed(encrypted, weight, bias, backend, output_chunk_size=2)
    linear = decrypt_packed_tensor(packed, backend)

    assert torch.allclose(linear, weight @ x + bias, rtol=1e-4, atol=1e-4)


def test_packed_poly_silu_matches_torch_simulated():
    backend = _backend()
    x = torch.tensor([[-0.2, 0.1, 0.3], [0.4, -0.5, 0.6]], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend)
    decrypted = decrypt_packed_tensor(packed_poly_silu(encrypted, backend), backend)

    assert torch.allclose(decrypted, 0.5 * x + 0.25 * x * x)


def test_packed_depthwise_causal_conv1d_matches_torch_simulated():
    backend = _backend()
    x = torch.tensor(
        [
            [0.1, -0.2, 0.3],
            [0.4, 0.5, -0.6],
            [-0.7, 0.8, 0.9],
        ],
        dtype=torch.float64,
    )
    weight = torch.tensor(
        [
            [[0.2, -0.1]],
            [[-0.3, 0.4]],
            [[0.5, 0.1]],
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.01, -0.02, 0.03], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend, chunk_size=4)
    conv = packed_depthwise_causal_conv1d(encrypted, weight, bias, backend)
    decrypted = decrypt_packed_tensor(conv, backend)
    plain = torch.nn.functional.conv1d(
        x.T.unsqueeze(0),
        weight,
        bias=bias,
        groups=3,
        padding=1,
    ).squeeze(0).T[: x.shape[0]]

    assert conv.shape == x.shape
    assert conv.chunk_size == 4
    assert torch.allclose(decrypted, plain)


def test_packed_depthwise_causal_conv1d_silu_matches_torch_simulated():
    backend = _backend()
    x = torch.tensor([[0.1, -0.2], [0.4, 0.5]], dtype=torch.float64)
    weight = torch.tensor([[[0.2]], [[-0.3]]], dtype=torch.float64)
    bias = torch.tensor([0.01, -0.02], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend)
    conv = packed_depthwise_causal_conv1d(encrypted, weight, bias, backend, apply_silu=True)
    decrypted = decrypt_packed_tensor(conv, backend)
    plain_conv = torch.nn.functional.conv1d(
        x.T.unsqueeze(0),
        weight,
        bias=bias,
        groups=2,
    ).squeeze(0).T
    plain = 0.5 * plain_conv + 0.25 * plain_conv * plain_conv

    assert torch.allclose(decrypted, plain)


def test_packed_depthwise_causal_conv1d_real_openfhe_matches_torch():
    try:
        import openfhe  # noqa: F401
    except Exception as exc:
        pytest.skip(f"OpenFHE Python bindings unavailable: {exc}")
    backend = _backend(real=True)
    x = torch.tensor([[0.1, -0.2], [0.4, 0.5]], dtype=torch.float64)
    weight = torch.tensor([[[0.2, -0.1]], [[-0.3, 0.4]]], dtype=torch.float64)
    bias = torch.tensor([0.01, -0.02], dtype=torch.float64)

    encrypted = encrypt_packed_tensor(x, backend, chunk_size=4)
    conv = packed_depthwise_causal_conv1d(encrypted, weight, bias, backend)
    decrypted = decrypt_packed_tensor(conv, backend)
    plain = torch.nn.functional.conv1d(
        x.T.unsqueeze(0),
        weight,
        bias=bias,
        groups=2,
        padding=1,
    ).squeeze(0).T[: x.shape[0]]

    assert torch.allclose(decrypted, plain, rtol=1e-4, atol=1e-4)
