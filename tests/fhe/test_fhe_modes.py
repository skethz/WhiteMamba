import pytest
import torch

from mamba_ssm.fhe.config import FHEConfig, is_fhe_enabled
from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def _tiny_mamba2_config(mode: int) -> MambaConfig:
    return make_fhe_mamba_config(
        MambaConfig(
            d_model=2,
            n_layer=1,
            vocab_size=8,
            ssm_cfg={
                "layer": "Mamba2",
                "d_state": 1,
                "d_conv": 1,
                "expand": 1,
                "headdim": 1,
                "d_ssm": 1,
                "ngroups": 1,
                "rmsnorm": True,
            },
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=8,
        ),
        fhe_mode=mode,
    )


def _tiny_mamba2_model(mode: int) -> MambaLMHeadModel:
    model = MambaLMHeadModel(_tiny_mamba2_config(mode)).double()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.05, 0.05)
        model.backbone.norm_f.weight.fill_(1.0)
        model.backbone.norm_f.bias.zero_()
        model.backbone.layers[0].norm.weight.fill_(1.0)
        model.backbone.layers[0].norm.bias.zero_()
    return model


def test_fhe_config_mode_table():
    expected = {
        0: (False, False, False),
        1: (False, True, True),
        2: (True, False, True),
        3: (True, True, True),
    }

    for mode, flags in expected.items():
        cfg = FHEConfig(mode=mode)
        assert (cfg.fhe_training, cfg.fhe_inference, cfg.enabled) == flags
        assert cfg.mode == mode


def test_fhe_config_enabled_true_is_backward_compatible_inference_mode():
    cfg = FHEConfig.from_any({"enabled": True})

    assert cfg.mode == 1
    assert not cfg.fhe_training
    assert cfg.fhe_inference
    assert is_fhe_enabled(cfg)


def test_make_fhe_mamba_config_preserves_requested_mode():
    for mode in (1, 2, 3):
        cfg = FHEConfig.from_any(_tiny_mamba2_config(mode).fhe_cfg)

        assert cfg.mode == mode
        assert cfg.fhe_training == (mode in (2, 3))
        assert cfg.fhe_inference == (mode in (1, 3))


def test_mode2_training_only_rejects_encrypted_inference():
    model = _tiny_mamba2_model(mode=2)
    backend = OpenFHECKKSBackend(
        FHEConfig(enabled=True, simulate_when_openfhe_missing=True, force_simulation=True, slot_count=8)
    )
    hidden = torch.full((1, 2), 0.01, dtype=torch.float64)

    with pytest.raises(NotImplementedError, match="FHE inference is not enabled for mode 2"):
        model.forward_packed_encrypted_hidden(hidden, backend, num_last_tokens=1, max_output_features=4)


def test_mode3_allows_encrypted_inference_and_training():
    model = _tiny_mamba2_model(mode=3)
    backend = OpenFHECKKSBackend(
        FHEConfig(enabled=True, simulate_when_openfhe_missing=True, force_simulation=True, slot_count=8)
    )
    hidden = torch.full((1, 2), 0.01, dtype=torch.float64)

    encrypted = model.forward_packed_encrypted_hidden(
        hidden,
        backend,
        num_last_tokens=1,
        max_output_features=4,
    )

    assert encrypted.shape == (1, 4)
    metrics = model.train_encrypted_batch(
        torch.tensor([[1, 2]], dtype=torch.long),
        labels=torch.tensor([[2, 3]], dtype=torch.long),
        backend=backend,
        lr=0.01,
        candidate_token_ids=[2, 3],
    )

    assert metrics.mode == "client_assisted"
    assert metrics.candidate_token_ids == [2, 3]


def test_mode1_rejects_encrypted_training_entrypoint():
    model = _tiny_mamba2_model(mode=1)

    with pytest.raises(NotImplementedError, match="FHE training is not enabled for mode 1"):
        model.train_encrypted_batch()
