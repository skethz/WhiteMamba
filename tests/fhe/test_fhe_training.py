import math

import pytest
import torch

from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
from mamba_ssm.fhe.training import (
    PlaintextTrainingConfig,
    distillation_kl_loss,
    fit_plaintext_student,
    language_model_loss,
    make_language_model_batch,
    train_plaintext_step,
)
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def _tiny_fhe_lm(seed: int = 0):
    torch.manual_seed(seed)
    config = make_fhe_mamba_config(
        MambaConfig(
            d_model=4,
            n_layer=1,
            vocab_size=16,
            ssm_cfg={
                "layer": "Mamba1",
                "d_state": 2,
                "d_conv": 2,
                "expand": 1,
                "dt_rank": 1,
            },
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=8,
        )
    )
    return MambaLMHeadModel(config)


def test_make_language_model_batch_shapes_and_shift():
    tokens = torch.arange(12)
    input_ids, labels = make_language_model_batch(
        tokens,
        batch_size=3,
        seq_len=4,
        generator=torch.Generator().manual_seed(0),
    )

    assert input_ids.shape == (3, 4)
    assert labels.shape == (3, 4)
    assert torch.equal(labels[:, :-1], input_ids[:, 1:])


def test_plaintext_losses_are_finite():
    student_logits = torch.randn(2, 3, 7)
    teacher_logits = torch.randn(2, 3, 7)
    labels = torch.randint(0, 7, (2, 3))

    ce = language_model_loss(student_logits, labels)
    kl = distillation_kl_loss(student_logits, teacher_logits, temperature=2.0)

    assert torch.isfinite(ce)
    assert torch.isfinite(kl)
    assert kl >= 0


def test_distillation_step_requires_teacher():
    student = _tiny_fhe_lm(seed=1)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    input_ids = torch.randint(0, 16, (2, 4))
    labels = torch.randint(0, 16, (2, 4))
    cfg = PlaintextTrainingConfig(seq_len=4, batch_size=2, steps=1, distill_weight=1.0)

    with pytest.raises(ValueError, match="requires a teacher"):
        train_plaintext_step(student, input_ids, labels, optimizer, cfg)


def test_fit_plaintext_student_runs_supervised_and_distilled_updates():
    student = _tiny_fhe_lm(seed=2)
    teacher = _tiny_fhe_lm(seed=3)
    before = [param.detach().clone() for param in student.parameters()]
    tokens = torch.randint(0, 16, (48,), generator=torch.Generator().manual_seed(4))
    cfg = PlaintextTrainingConfig(
        seq_len=4,
        batch_size=2,
        steps=3,
        lr=1e-3,
        ce_weight=0.5,
        distill_weight=0.5,
        temperature=2.0,
        seed=5,
    )

    metrics = fit_plaintext_student(student, tokens, cfg, teacher=teacher)

    assert len(metrics) == 3
    assert all(math.isfinite(item.loss) for item in metrics)
    assert all(item.ce_loss is not None for item in metrics)
    assert all(item.distill_loss is not None for item in metrics)
    assert any(
        not torch.allclose(param.detach(), old)
        for param, old in zip(student.parameters(), before)
    )


def test_plaintext_training_rejects_nonfinite_loss():
    class BadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, input_ids):
            logits = self.weight * torch.full(
                (*input_ids.shape, 4),
                float("nan"),
                dtype=torch.float32,
                device=input_ids.device,
            )
            return type("Output", (), {"logits": logits})()

    cfg = PlaintextTrainingConfig(seq_len=1, batch_size=1, steps=1, fail_on_nonfinite=True)

    with pytest.raises(FloatingPointError, match="Non-finite plaintext training loss"):
        fit_plaintext_student(BadModel(), torch.tensor([0, 1, 2]), cfg)
