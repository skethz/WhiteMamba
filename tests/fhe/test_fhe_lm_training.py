import copy

import pytest
import torch

from mamba_ssm.fhe import FHEConfig, plaintext_lm_head_candidate_train_step
from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def _tiny_trainable_mamba2(seed: int = 0, mode: int = 2) -> MambaLMHeadModel:
    torch.manual_seed(seed)
    config = make_fhe_mamba_config(
        MambaConfig(
            d_model=3,
            n_layer=1,
            vocab_size=8,
            ssm_cfg={
                "layer": "Mamba2",
                "d_state": 1,
                "d_conv": 1,
                "expand": 1,
                "headdim": 1,
                "d_ssm": 3,
                "ngroups": 1,
                "rmsnorm": True,
            },
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=8,
        ),
        fhe_mode=mode,
    )
    model = MambaLMHeadModel(config).double()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.04, 0.04)
        model.backbone.norm_f.weight.fill_(1.0)
        model.backbone.norm_f.bias.zero_()
        model.backbone.layers[0].norm.weight.fill_(1.0)
        model.backbone.layers[0].norm.bias.zero_()
    return model


def _training_backend() -> OpenFHECKKSBackend:
    return OpenFHECKKSBackend(
        FHEConfig(mode=2, force_simulation=True, simulate_when_openfhe_missing=True, slot_count=8)
    )


def _hidden_and_labels(model: MambaLMHeadModel):
    input_ids = torch.tensor([[1, 2]], dtype=torch.long)
    labels = torch.tensor([[2, 3]], dtype=torch.long)
    with torch.no_grad():
        hidden = model.backbone(input_ids).detach().double()
    return input_ids, hidden, labels


def test_train_encrypted_batch_rejects_missing_training_mode():
    model = _tiny_trainable_mamba2(mode=1)

    with pytest.raises(NotImplementedError, match="FHE training is not enabled for mode 1"):
        model.train_encrypted_batch(torch.tensor([[1, 2]]), labels=torch.tensor([[2, 3]]), backend=_training_backend())


def test_client_assisted_lm_head_training_matches_plaintext_reference():
    plain = _tiny_trainable_mamba2(seed=10, mode=2)
    encrypted = copy.deepcopy(plain)
    _, hidden, labels = _hidden_and_labels(plain)

    plain_metrics = plaintext_lm_head_candidate_train_step(
        plain.lm_head,
        hidden,
        labels,
        lr=0.05,
        candidate_token_ids=[2, 3],
    )
    enc_metrics = encrypted.train_encrypted_batch(
        hidden_states=hidden,
        labels=labels,
        backend=_training_backend(),
        lr=0.05,
        candidate_token_ids=[2, 3],
        update_mode="client_assisted",
    )

    assert enc_metrics.loss == pytest.approx(plain_metrics.loss, abs=1e-10)
    assert torch.allclose(encrypted.lm_head.weight[[2, 3]], plain.lm_head.weight[[2, 3]], atol=1e-10)


def test_fully_encrypted_lm_head_training_matches_plaintext_reference():
    plain = _tiny_trainable_mamba2(seed=11, mode=2)
    encrypted = copy.deepcopy(plain)
    _, hidden, labels = _hidden_and_labels(plain)

    plain_metrics = plaintext_lm_head_candidate_train_step(
        plain.lm_head,
        hidden,
        labels,
        lr=0.05,
        candidate_token_ids=[2, 3],
    )
    enc_metrics, state = encrypted.train_encrypted_batch(
        hidden_states=hidden,
        labels=labels,
        backend=_training_backend(),
        lr=0.05,
        candidate_token_ids=[2, 3],
        update_mode="fully_encrypted",
        decrypt_fully_encrypted_to_model=True,
    )

    assert state.candidate_token_ids == [2, 3]
    assert enc_metrics.loss == pytest.approx(plain_metrics.loss, abs=1e-10)
    assert torch.allclose(encrypted.lm_head.weight[[2, 3]], plain.lm_head.weight[[2, 3]], atol=1e-10)


def test_train_encrypted_batch_can_use_real_mamba2_input_ids_surface():
    plain = _tiny_trainable_mamba2(seed=12, mode=2)
    encrypted = copy.deepcopy(plain)
    input_ids, hidden, labels = _hidden_and_labels(plain)

    plaintext_lm_head_candidate_train_step(
        plain.lm_head,
        hidden,
        labels,
        lr=0.01,
        candidate_token_ids=[2, 3],
    )
    metrics = encrypted.train_encrypted_batch(
        input_ids=input_ids,
        labels=labels,
        backend=_training_backend(),
        lr=0.01,
        candidate_token_ids=[2, 3],
        update_mode="client_assisted",
    )

    assert metrics.hidden_source == "plaintext_backbone_hidden_encrypted"
    assert torch.allclose(encrypted.lm_head.weight[[2, 3]], plain.lm_head.weight[[2, 3]], atol=1e-10)
