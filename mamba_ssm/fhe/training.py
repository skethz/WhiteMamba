from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class PlaintextTrainingConfig:
    seq_len: int = 128
    batch_size: int = 4
    steps: int = 100
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0
    ce_weight: float = 1.0
    distill_weight: float = 0.0
    temperature: float = 2.0
    parameter_clamp: float | None = None
    fail_on_nonfinite: bool = True
    seed: int = 0
    log_every: int = 10

    def validate(self) -> None:
        if self.seq_len < 1:
            raise ValueError("seq_len must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.ce_weight < 0 or self.distill_weight < 0:
            raise ValueError("loss weights must be non-negative")
        if self.ce_weight == 0 and self.distill_weight == 0:
            raise ValueError("at least one loss weight must be non-zero")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.parameter_clamp is not None and self.parameter_clamp <= 0:
            raise ValueError("parameter_clamp must be positive")

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


@dataclass
class TrainingMetrics:
    step: int
    loss: float
    ce_loss: float | None
    distill_loss: float | None
    grad_norm: float | None

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


def make_language_model_batch(
    token_ids: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator | None = None,
    device=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    token_ids = token_ids.detach().long().flatten()
    if token_ids.numel() < seq_len + 1:
        raise ValueError(
            f"Need at least {seq_len + 1} token ids for seq_len={seq_len}, got {token_ids.numel()}"
        )
    starts = torch.randint(
        0,
        token_ids.numel() - seq_len,
        (batch_size,),
        generator=generator,
        device=token_ids.device,
    )
    chunks = torch.stack([token_ids[start : start + seq_len + 1] for start in starts.tolist()])
    input_ids = chunks[:, :-1].to(device=device)
    labels = chunks[:, 1:].to(device=device)
    return input_ids, labels


def language_model_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))


def distillation_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 2.0,
) -> torch.Tensor:
    vocab = min(student_logits.shape[-1], teacher_logits.shape[-1])
    student = student_logits[..., :vocab] / temperature
    teacher = teacher_logits[..., :vocab] / temperature
    return F.kl_div(
        F.log_softmax(student, dim=-1),
        F.softmax(teacher, dim=-1),
        reduction="batchmean",
    ) * (temperature * temperature)


def _forward_logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    output = model(input_ids)
    return output.logits if hasattr(output, "logits") else output


def _clamp_module_parameters(module: nn.Module, limit: float) -> None:
    with torch.no_grad():
        for param in module.parameters():
            param.clamp_(min=-limit, max=limit)


def train_plaintext_step(
    student: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    cfg: PlaintextTrainingConfig,
    *,
    teacher: nn.Module | None = None,
    step: int = 0,
) -> TrainingMetrics:
    cfg.validate()
    if cfg.distill_weight > 0 and teacher is None:
        raise ValueError("distill_weight > 0 requires a teacher model")

    student.train()
    optimizer.zero_grad(set_to_none=True)
    student_logits = _forward_logits(student, input_ids)

    ce = None
    loss = student_logits.new_zeros(())
    if cfg.ce_weight > 0:
        ce = language_model_loss(student_logits, labels)
        loss = loss + cfg.ce_weight * ce

    distill = None
    if cfg.distill_weight > 0:
        teacher.eval()
        with torch.no_grad():
            teacher_logits = _forward_logits(teacher, input_ids)
        distill = distillation_kl_loss(
            student_logits,
            teacher_logits,
            temperature=cfg.temperature,
        )
        loss = loss + cfg.distill_weight * distill

    if cfg.fail_on_nonfinite and not torch.isfinite(loss):
        raise FloatingPointError(
            "Non-finite plaintext training loss. Lower the learning rate, clamp imported "
            "parameters before training, or calibrate the polynomial FHE approximation."
        )

    loss.backward()
    grad_norm = None
    if cfg.grad_clip is not None:
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
        grad_norm = float(grad_norm_tensor.detach().cpu())
    optimizer.step()

    if cfg.parameter_clamp is not None:
        _clamp_module_parameters(student, cfg.parameter_clamp)

    return TrainingMetrics(
        step=step,
        loss=float(loss.detach().cpu()),
        ce_loss=None if ce is None else float(ce.detach().cpu()),
        distill_loss=None if distill is None else float(distill.detach().cpu()),
        grad_norm=grad_norm,
    )


def fit_plaintext_student(
    student: nn.Module,
    token_ids: torch.Tensor,
    cfg: PlaintextTrainingConfig,
    *,
    teacher: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    device=None,
    callback: Callable[[TrainingMetrics], None] | None = None,
) -> list[TrainingMetrics]:
    cfg.validate()
    device = device if device is not None else next(student.parameters()).device
    token_ids = token_ids.detach().long().cpu()
    student.to(device)
    if teacher is not None:
        teacher.to(device)
        teacher.eval()

    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed)
    if optimizer is None:
        optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    metrics = []
    if cfg.parameter_clamp is not None:
        _clamp_module_parameters(student, cfg.parameter_clamp)
        if teacher is not None:
            _clamp_module_parameters(teacher, cfg.parameter_clamp)

    for step in range(1, cfg.steps + 1):
        input_ids, labels = make_language_model_batch(
            token_ids,
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            generator=generator,
            device=device,
        )
        item = train_plaintext_step(
            student,
            input_ids,
            labels,
            optimizer,
            cfg,
            teacher=teacher,
            step=step,
        )
        metrics.append(item)
        if callback is not None:
            callback(item)
    return metrics
