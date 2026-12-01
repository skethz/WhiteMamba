import pytest
import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.packed_ops import decrypt_packed_tensor
from mamba_ssm.fhe.plaintext_reference import FHEMamba2, FHEMamba3


def _backend(real=False):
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


def _mamba2(seed=0):
    torch.manual_seed(seed)
    module = FHEMamba2(
        d_model=4,
        d_state=1,
        d_conv=1,
        expand=1,
        headdim=2,
        ngroups=1,
        rmsnorm=True,
        bias=True,
        fhe_cfg={"enabled": True},
    ).double()
    with torch.no_grad():
        for param in module.parameters():
            param.uniform_(-0.1, 0.1)
    return module


def _mamba2_with_mlp(seed=0):
    torch.manual_seed(seed)
    module = FHEMamba2(
        d_model=4,
        d_state=1,
        d_conv=2,
        expand=1,
        headdim=1,
        d_ssm=2,
        ngroups=1,
        rmsnorm=True,
        bias=True,
        fhe_cfg={"enabled": True},
    ).double()
    with torch.no_grad():
        for param in module.parameters():
            param.uniform_(-0.1, 0.1)
    return module


def _mamba3(seed=0, is_mimo=False):
    torch.manual_seed(seed)
    module = FHEMamba3(
        d_model=4,
        d_state=2,
        expand=1,
        headdim=2,
        ngroups=1,
        rope_fraction=1.0,
        is_mimo=is_mimo,
        mimo_rank=2,
        fhe_cfg={"enabled": True},
    ).double()
    with torch.no_grad():
        for param in module.parameters():
            param.uniform_(-0.1, 0.1)
    return module


def _assert_projection_helpers(module, backend):
    hidden = torch.randn(module.d_model, dtype=torch.float64) * 0.1
    in_proj = decrypt_packed_tensor(
        module.in_proj_packed_encrypted(hidden, backend, output_chunk_size=5),
        backend,
    )
    plain_in = module.in_proj(hidden)
    assert torch.allclose(in_proj, plain_in, rtol=1e-8 if backend.is_simulated else 1e-4, atol=1e-8 if backend.is_simulated else 1e-4)

    inner = torch.randn(module.out_proj.weight.shape[1], dtype=torch.float64) * 0.1
    out_proj = decrypt_packed_tensor(
        module.out_proj_packed_encrypted(inner, backend, output_chunk_size=3),
        backend,
    )
    plain_out = module.out_proj(inner)
    assert torch.allclose(out_proj, plain_out, rtol=1e-8 if backend.is_simulated else 1e-4, atol=1e-8 if backend.is_simulated else 1e-4)


def test_mamba2_packed_projection_helpers_simulated():
    _assert_projection_helpers(_mamba2(seed=1), _backend())


def test_mamba2_packed_xbc_conv_helper_simulated():
    backend = _backend()
    module = _mamba2_with_mlp(seed=5)
    hidden = torch.randn(3, module.d_model, dtype=torch.float64) * 0.1
    projected = module.in_proj(hidden)

    encrypted = module.xbc_conv_packed_encrypted(projected, backend)
    decrypted = decrypt_packed_tensor(encrypted, backend)

    d_in_proj = module.in_proj.weight.shape[0]
    d_mlp = (d_in_proj - 2 * module.d_ssm - 2 * module.ngroups * module.d_state - module.nheads) // 2
    xbc_offset = 2 * d_mlp + module.d_ssm
    conv_dim = module.d_ssm + 2 * module.ngroups * module.d_state
    xbc = projected[:, xbc_offset : xbc_offset + conv_dim]
    plain_conv = torch.nn.functional.conv1d(
        xbc.T.unsqueeze(0),
        module.conv1d.weight,
        bias=module.conv1d.bias,
        groups=conv_dim,
        padding=module.d_conv - 1,
    ).squeeze(0).T[: hidden.shape[0]]
    plain = 0.5 * plain_conv + 0.25 * plain_conv * plain_conv

    assert encrypted.shape == (hidden.shape[0], conv_dim)
    assert torch.allclose(decrypted, plain, rtol=1e-8, atol=1e-8)


def test_mamba2_packed_forward_simulated_matches_plaintext():
    backend = _backend()
    module = _mamba2_with_mlp(seed=6)
    hidden = torch.randn(2, module.d_model, dtype=torch.float64) * 0.1

    encrypted = module.forward_packed_encrypted(hidden, backend)
    decrypted = decrypt_packed_tensor(encrypted, backend)
    plain = module(hidden.unsqueeze(0)).squeeze(0)

    assert encrypted.shape == tuple(plain.shape)
    assert torch.allclose(decrypted, plain, rtol=1e-8, atol=1e-8)


def test_mamba3_siso_packed_projection_helpers_simulated():
    _assert_projection_helpers(_mamba3(seed=2, is_mimo=False), _backend())


def test_mamba3_mimo_packed_projection_helpers_simulated():
    _assert_projection_helpers(_mamba3(seed=3, is_mimo=True), _backend())


def test_mamba3_siso_packed_forward_simulated_matches_plaintext():
    backend = _backend()
    module = _mamba3(seed=7, is_mimo=False)
    hidden = torch.randn(2, module.d_model, dtype=torch.float64) * 0.1

    encrypted = module.forward_packed_encrypted(hidden, backend)
    decrypted = decrypt_packed_tensor(encrypted, backend)
    plain = module(hidden.unsqueeze(0)).squeeze(0)

    assert encrypted.shape == tuple(plain.shape)
    assert torch.allclose(decrypted, plain, rtol=1e-8, atol=1e-8)


def test_mamba3_mimo_packed_forward_simulated_matches_plaintext():
    backend = _backend()
    module = _mamba3(seed=8, is_mimo=True)
    hidden = torch.randn(2, module.d_model, dtype=torch.float64) * 0.1

    encrypted = module.forward_packed_encrypted(hidden, backend)
    decrypted = decrypt_packed_tensor(encrypted, backend)
    plain = module(hidden.unsqueeze(0)).squeeze(0)

    assert encrypted.shape == tuple(plain.shape)
    assert torch.allclose(decrypted, plain, rtol=1e-8, atol=1e-8)


def test_mamba2_packed_projection_helpers_real_openfhe():
    try:
        import openfhe  # noqa: F401
    except Exception as exc:
        pytest.skip(f"OpenFHE Python bindings unavailable: {exc}")
    _assert_projection_helpers(_mamba2(seed=4), _backend(real=True))
