import pytest
import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.packed_ops import decrypt_packed_tensor
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def _tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = make_fhe_mamba_config(
        MambaConfig(
            d_model=5,
            n_layer=1,
            vocab_size=11,
            ssm_cfg={"layer": "Mamba1", "d_state": 1, "d_conv": 1, "expand": 1, "dt_rank": 1},
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=1,
        )
    )
    model = MambaLMHeadModel(cfg).double()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.1, 0.1)
    return model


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


def test_packed_lm_head_matches_plaintext_simulated():
    model = _tiny_model(seed=1)
    backend = _backend()
    hidden = torch.randn(model.config.d_model, dtype=torch.float64) * 0.1

    encrypted = model.forward_packed_encrypted_lm_head(hidden, backend, output_chunk_size=4)
    decrypted = decrypt_packed_tensor(encrypted, backend)
    plain = model.lm_head(hidden)

    assert encrypted.shape == (model.backbone.embedding.num_embeddings,)
    assert encrypted.chunk_size == 4
    assert torch.allclose(decrypted, plain)


def test_packed_lm_head_real_openfhe_matches_plaintext():
    try:
        import openfhe  # noqa: F401
    except Exception as exc:
        pytest.skip(f"OpenFHE Python bindings unavailable: {exc}")
    model = _tiny_model(seed=2)
    backend = _backend(real=True)
    hidden = torch.randn(model.config.d_model, dtype=torch.float64) * 0.1

    encrypted = model.forward_packed_encrypted_lm_head(
        hidden,
        backend,
        max_output_features=6,
        output_chunk_size=3,
    )
    decrypted = decrypt_packed_tensor(encrypted, backend)
    plain = model.lm_head(hidden)[:6]

    assert encrypted.shape == (6,)
    assert torch.allclose(decrypted, plain, rtol=1e-4, atol=1e-4)
