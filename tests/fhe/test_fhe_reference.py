import torch
import pytest

from mamba_ssm.fhe import FHEConfig, FHEMamba1, FHEMamba2, FHEMamba3, FHEWeightlessMamba
from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.packed_ops import decrypt_packed_tensor
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def test_fhe_reference_blocks_shape_and_finite():
    torch.manual_seed(0)
    cfg = FHEConfig(enabled=True)
    x = torch.randn(2, 5, 8)
    cases = [
        FHEMamba1(d_model=8, d_state=4, d_conv=3, expand=2, fhe_cfg=cfg),
        FHEMamba2(d_model=8, d_state=4, d_conv=3, expand=2, headdim=4, ngroups=1, fhe_cfg=cfg),
        FHEMamba3(d_model=8, d_state=4, expand=2, headdim=4, ngroups=1, is_mimo=False, fhe_cfg=cfg),
        FHEMamba3(d_model=8, d_state=4, expand=2, headdim=4, ngroups=1, is_mimo=True, mimo_rank=2, fhe_cfg=cfg),
        FHEWeightlessMamba(d_model=8, d_state=4, d_conv=3, fhe_cfg=cfg),
    ]
    for module in cases:
        y = module(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()


def test_fhe_config_wires_lm_blocks():
    torch.manual_seed(0)
    layer_cfgs = {
        "Mamba1": {"layer": "Mamba1", "d_state": 4, "d_conv": 3, "expand": 2},
        "Mamba2": {"layer": "Mamba2", "d_state": 4, "d_conv": 3, "expand": 2, "headdim": 4},
        "Mamba3": {"layer": "Mamba3", "d_state": 4, "expand": 2, "headdim": 4, "is_mimo": True, "mimo_rank": 2},
        "WeightlessMamba": {"layer": "WeightlessMamba", "d_state": 4, "d_conv": 3},
    }
    tokens = torch.randint(0, 16, (2, 5))
    for ssm_cfg in layer_cfgs.values():
        config = MambaConfig(
            d_model=8,
            n_layer=1,
            vocab_size=16,
            ssm_cfg=ssm_cfg,
            fhe_cfg={"enabled": True},
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=8,
        )
        model = MambaLMHeadModel(config)
        logits = model(tokens).logits
        assert logits.shape == (2, 5, 16)
        assert torch.isfinite(logits).all()
        assert model.backbone.fused_add_norm is False


def test_ckks_backend_simulation_round_trip_and_ops():
    backend = OpenFHECKKSBackend(
        FHEConfig(enabled=True, slot_count=8, simulate_when_openfhe_missing=True)
    )
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    c = backend.encrypt_tensor(x)
    out = backend.decrypt_tensor(backend.add(backend.mul_plain(c, 2.0), c), shape=x.shape)
    assert torch.allclose(out, 3.0 * x)


def test_ckks_backend_real_round_trip_and_ops():
    try:
        import openfhe  # noqa: F401
    except Exception as exc:
        pytest.skip(f"OpenFHE Python bindings unavailable: {exc}")
    backend = OpenFHECKKSBackend(
        FHEConfig(enabled=True, multiplicative_depth_budget=2, scale_bits=30, slot_count=8)
    )
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    c = backend.encrypt_tensor(x)
    out = backend.decrypt_tensor(backend.add(backend.mul_plain(c, 2.0), c), shape=x.shape)
    assert torch.allclose(out, 3.0 * x, rtol=1e-4, atol=1e-4)


def _tiny_mamba1_for_encrypted_test(cfg):
    torch.manual_seed(7)
    model = FHEMamba1(
        d_model=1,
        d_state=1,
        d_conv=1,
        expand=1,
        dt_rank=1,
        bias=False,
        conv_bias=True,
        fhe_cfg=cfg,
    ).double()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.1, 0.1)
        model.A_log.zero_()
        model.D.fill_(0.25)
        model.dt_proj.bias.zero_()
    return model


def test_mamba1_encrypted_forward_matches_plaintext_simulated():
    cfg = FHEConfig(
        enabled=True,
        multiplicative_depth_budget=16,
        scale_bits=40,
        slot_count=8,
        simulate_when_openfhe_missing=True,
    )
    backend = OpenFHECKKSBackend(cfg)
    model = _tiny_mamba1_for_encrypted_test(cfg)
    x = torch.tensor([[[0.05]]], dtype=torch.float64)
    plain = model(x).detach()
    encrypted = model.forward_encrypted(x, backend)
    decrypted = backend.decrypt_tensor_scalarwise(encrypted)
    assert torch.allclose(decrypted, plain, rtol=1e-8, atol=1e-8)


def test_mamba1_encrypted_forward_matches_plaintext_openfhe():
    try:
        import openfhe  # noqa: F401
    except Exception as exc:
        pytest.skip(f"OpenFHE Python bindings unavailable: {exc}")
    cfg = FHEConfig(
        enabled=True,
        multiplicative_depth_budget=16,
        scale_bits=40,
        slot_count=8,
    )
    backend = OpenFHECKKSBackend(cfg)
    model = _tiny_mamba1_for_encrypted_test(cfg)
    x = torch.tensor([[[0.05]]], dtype=torch.float64)
    plain = model(x).detach()
    encrypted = model.forward_encrypted(x, backend)
    decrypted = backend.decrypt_tensor_scalarwise(encrypted)
    assert torch.allclose(decrypted, plain, rtol=2e-3, atol=2e-3)


def _tiny_weightless_for_encrypted_test(cfg):
    return FHEWeightlessMamba(
        d_model=2,
        d_state=1,
        d_conv=2,
        dt_scale=0.125,
        state_scale=0.1,
        skip_scale=0.25,
        fhe_cfg=cfg,
    ).double()


def test_weightless_mamba_has_no_trainable_parameters():
    model = _tiny_weightless_for_encrypted_test(FHEConfig(enabled=True))

    assert sum(param.numel() for param in model.parameters()) == 0
    assert set(model.state_dict()) == {
        "conv_kernel",
        "A",
        "B",
        "C",
        "dt_bias",
        "dt_scale",
        "gate_scale",
        "skip_scale",
    }


def test_weightless_mamba_encrypted_forward_matches_plaintext_simulated():
    cfg = FHEConfig(
        enabled=True,
        multiplicative_depth_budget=12,
        scale_bits=40,
        slot_count=8,
        simulate_when_openfhe_missing=True,
        force_simulation=True,
    )
    backend = OpenFHECKKSBackend(cfg)
    model = _tiny_weightless_for_encrypted_test(cfg)
    x = torch.tensor([[[0.02, -0.03], [0.01, 0.04]]], dtype=torch.float64)

    plain = model(x).detach()
    encrypted = model.forward_encrypted(x, backend)
    decrypted = backend.decrypt_tensor_scalarwise(encrypted)

    assert encrypted.shape == tuple(plain.shape)
    assert torch.allclose(decrypted, plain, rtol=1e-8, atol=1e-8)


def test_weightless_mamba_packed_forward_matches_plaintext_simulated():
    cfg = FHEConfig(
        enabled=True,
        multiplicative_depth_budget=12,
        scale_bits=40,
        slot_count=8,
        simulate_when_openfhe_missing=True,
        force_simulation=True,
    )
    backend = OpenFHECKKSBackend(cfg)
    model = _tiny_weightless_for_encrypted_test(cfg)
    x = torch.tensor([[0.02, -0.03], [0.01, 0.04]], dtype=torch.float64)

    plain = model(x.unsqueeze(0)).detach().squeeze(0)
    encrypted = model.forward_packed_encrypted(x, backend)
    decrypted = decrypt_packed_tensor(encrypted, backend)

    assert encrypted.shape == tuple(plain.shape)
    assert torch.allclose(decrypted, plain, rtol=1e-8, atol=1e-8)
