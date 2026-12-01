import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.packed_ops import decrypt_packed_tensor
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def _tiny_lm(ssm_cfg, seed=0):
    torch.manual_seed(seed)
    config = make_fhe_mamba_config(
        MambaConfig(
            d_model=2,
            n_layer=1,
            vocab_size=8,
            ssm_cfg=ssm_cfg,
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=8,
        )
    )
    model = MambaLMHeadModel(config).double()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.05, 0.05)
        model.backbone.norm_f.weight.fill_(1.0)
        model.backbone.norm_f.bias.zero_()
        model.backbone.layers[0].norm.weight.fill_(1.0)
        model.backbone.layers[0].norm.bias.zero_()
    return model


def _assert_encrypted_logits_match_plaintext(model):
    cfg = FHEConfig(
        enabled=True,
        simulate_when_openfhe_missing=True,
        force_simulation=True,
        slot_count=8,
    )
    backend = OpenFHECKKSBackend(cfg)
    input_ids = torch.tensor([[1]], dtype=torch.long)
    with torch.no_grad():
        hidden = model.embed_input_ids_for_encryption(input_ids)
        plain = model(input_ids, num_last_tokens=1).logits.detach().double()
    encrypted = model.forward_encrypted_hidden(
        hidden,
        backend,
        num_last_tokens=1,
        max_output_features=plain.shape[-1],
    )
    decrypted = backend.decrypt_tensor_scalarwise(encrypted)
    assert encrypted.shape == tuple(plain.shape)
    assert torch.allclose(decrypted, plain, rtol=1e-8, atol=1e-8)


def _assert_packed_encrypted_logits_match_plaintext(model):
    cfg = FHEConfig(
        enabled=True,
        simulate_when_openfhe_missing=True,
        force_simulation=True,
        slot_count=8,
    )
    backend = OpenFHECKKSBackend(cfg)
    input_ids = torch.tensor([[1, 2]], dtype=torch.long)
    with torch.no_grad():
        hidden = model.embed_input_ids_for_encryption(input_ids).squeeze(0)
        plain = model(input_ids, num_last_tokens=1).logits.detach().double().squeeze(0)
    encrypted = model.forward_packed_encrypted_hidden(
        hidden,
        backend,
        num_last_tokens=1,
        max_output_features=plain.shape[-1],
    )
    decrypted = decrypt_packed_tensor(encrypted, backend)
    assert encrypted.shape == tuple(plain.shape)
    assert torch.allclose(decrypted, plain, rtol=1e-8, atol=1e-8)


def test_end_to_end_encrypted_logits_mamba1_simulated():
    model = _tiny_lm(
        {"layer": "Mamba1", "d_state": 1, "d_conv": 1, "expand": 1, "dt_rank": 1},
        seed=1,
    )
    _assert_encrypted_logits_match_plaintext(model)


def test_end_to_end_encrypted_logits_mamba2_simulated():
    model = _tiny_lm(
        {
            "layer": "Mamba2",
            "d_state": 1,
            "d_conv": 1,
            "expand": 1,
            "headdim": 1,
            "ngroups": 1,
            "rmsnorm": True,
        },
        seed=2,
    )
    _assert_encrypted_logits_match_plaintext(model)


def test_packed_end_to_end_encrypted_logits_mamba2_simulated():
    model = _tiny_lm(
        {
            "layer": "Mamba2",
            "d_state": 1,
            "d_conv": 2,
            "expand": 1,
            "headdim": 1,
            "d_ssm": 1,
            "ngroups": 1,
            "rmsnorm": True,
        },
        seed=22,
    )
    _assert_packed_encrypted_logits_match_plaintext(model)


def test_end_to_end_encrypted_logits_mamba3_siso_simulated():
    model = _tiny_lm(
        {
            "layer": "Mamba3",
            "d_state": 2,
            "expand": 1,
            "headdim": 1,
            "ngroups": 1,
            "rope_fraction": 1.0,
            "is_mimo": False,
        },
        seed=3,
    )
    _assert_encrypted_logits_match_plaintext(model)


def test_packed_end_to_end_encrypted_logits_mamba3_siso_simulated():
    model = _tiny_lm(
        {
            "layer": "Mamba3",
            "d_state": 2,
            "expand": 1,
            "headdim": 1,
            "ngroups": 1,
            "rope_fraction": 1.0,
            "is_mimo": False,
        },
        seed=33,
    )
    _assert_packed_encrypted_logits_match_plaintext(model)


def test_end_to_end_encrypted_logits_mamba3_mimo_simulated():
    model = _tiny_lm(
        {
            "layer": "Mamba3",
            "d_state": 2,
            "expand": 1,
            "headdim": 1,
            "ngroups": 1,
            "rope_fraction": 1.0,
            "is_mimo": True,
            "mimo_rank": 2,
        },
        seed=4,
    )
    _assert_encrypted_logits_match_plaintext(model)


def test_packed_end_to_end_encrypted_logits_mamba3_mimo_simulated():
    model = _tiny_lm(
        {
            "layer": "Mamba3",
            "d_state": 2,
            "expand": 1,
            "headdim": 1,
            "ngroups": 1,
            "rope_fraction": 1.0,
            "is_mimo": True,
            "mimo_rank": 2,
        },
        seed=44,
    )
    _assert_packed_encrypted_logits_match_plaintext(model)


def test_end_to_end_encrypted_logits_weightless_mamba_simulated():
    model = _tiny_lm(
        {"layer": "WeightlessMamba", "d_state": 1, "d_conv": 1},
        seed=5,
    )

    assert sum(param.numel() for param in model.backbone.layers[0].mixer.parameters()) == 0
    _assert_encrypted_logits_match_plaintext(model)


def test_packed_end_to_end_encrypted_logits_weightless_mamba_simulated():
    model = _tiny_lm(
        {"layer": "WeightlessMamba", "d_state": 1, "d_conv": 2},
        seed=55,
    )

    assert sum(param.numel() for param in model.backbone.layers[0].mixer.parameters()) == 0
    _assert_packed_encrypted_logits_match_plaintext(model)
