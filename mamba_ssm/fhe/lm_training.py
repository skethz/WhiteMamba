from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch
from torch import nn

from mamba_ssm.fhe.ckks_backend import CKKSArray, EncryptedTensor, OpenFHECKKSBackend


@dataclass
class FHELMHeadTrainConfig:
    lr: float = 1e-3
    candidate_token_ids: list[int] | None = None
    update_mode: str = "client_assisted"
    decrypt_fully_encrypted_to_model: bool = True

    def validate(self) -> None:
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.update_mode not in {"client_assisted", "fully_encrypted"}:
            raise ValueError("update_mode must be 'client_assisted' or 'fully_encrypted'")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class FHELMHeadTrainMetrics:
    mode: str
    loss: float
    candidate_token_ids: list[int]
    num_examples: int
    hidden_dim: int
    encrypted_weight_state: bool
    hidden_source: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class EncryptedLMHeadState:
    rows: dict[int, list[CKKSArray]]
    vocab_size: int
    hidden_dim: int

    @property
    def candidate_token_ids(self) -> list[int]:
        return sorted(self.rows)


def _candidate_ids_from_labels(
    labels: torch.Tensor,
    candidate_token_ids: Sequence[int] | None,
    *,
    vocab_size: int,
) -> list[int]:
    if candidate_token_ids is None:
        values = labels.detach().cpu().long().reshape(-1).tolist()
        candidates = sorted(set(int(value) for value in values if int(value) >= 0))
    else:
        candidates = sorted(set(int(value) for value in candidate_token_ids))
    if not candidates:
        raise ValueError("candidate_token_ids is empty and labels contain no non-negative targets")
    bad = [idx for idx in candidates if idx < 0 or idx >= vocab_size]
    if bad:
        raise ValueError(f"candidate_token_ids out of range for vocab_size={vocab_size}: {bad}")
    return candidates


def _flatten_hidden_and_labels(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hidden_states.ndim != 3:
        raise ValueError(f"Expected hidden_states shape (batch, seqlen, dim), got {tuple(hidden_states.shape)}")
    if labels.shape != hidden_states.shape[:2]:
        raise ValueError(
            f"Expected labels shape {tuple(hidden_states.shape[:2])}, got {tuple(labels.shape)}"
        )
    return hidden_states.detach().double().reshape(-1, hidden_states.shape[-1]), labels.detach().long().reshape(-1)


def plaintext_lm_head_candidate_train_step(
    lm_head: nn.Linear,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    *,
    lr: float,
    candidate_token_ids: Sequence[int] | None = None,
) -> FHELMHeadTrainMetrics:
    if lm_head.bias is not None:
        raise NotImplementedError("FHE LM-head training currently supports bias=False")
    if lr <= 0:
        raise ValueError("lr must be positive")
    hidden, flat_labels = _flatten_hidden_and_labels(hidden_states, labels)
    candidates = _candidate_ids_from_labels(
        flat_labels,
        candidate_token_ids,
        vocab_size=lm_head.weight.shape[0],
    )
    weight = lm_head.weight.detach().double()
    num_examples = int(hidden.shape[0])
    loss = 0.0
    grads = torch.zeros((len(candidates), hidden.shape[-1]), dtype=torch.float64)
    for example_idx in range(num_examples):
        x = hidden[example_idx]
        label = int(flat_labels[example_idx])
        for row_idx, token_id in enumerate(candidates):
            target = 1.0 if token_id == label else 0.0
            logit = torch.dot(weight[token_id], x)
            error = logit - target
            loss += 0.5 * float(error * error)
            grads[row_idx] += error * x
    loss /= float(num_examples)
    grads /= float(num_examples)
    with torch.no_grad():
        for row_idx, token_id in enumerate(candidates):
            lm_head.weight[token_id].sub_(grads[row_idx].to(device=lm_head.weight.device, dtype=lm_head.weight.dtype), alpha=lr)
    return FHELMHeadTrainMetrics(
        mode="plaintext_reference",
        loss=loss,
        candidate_token_ids=candidates,
        num_examples=num_examples,
        hidden_dim=int(hidden.shape[-1]),
        encrypted_weight_state=False,
        hidden_source="plaintext_hidden",
    )


def encrypt_lm_head_state(
    lm_head: nn.Linear,
    candidate_token_ids: Sequence[int],
    backend: OpenFHECKKSBackend,
) -> EncryptedLMHeadState:
    if lm_head.bias is not None:
        raise NotImplementedError("FHE LM-head training currently supports bias=False")
    rows = {}
    weight = lm_head.weight.detach().cpu().double()
    for token_id in candidate_token_ids:
        rows[int(token_id)] = [backend.encrypt_scalar(value) for value in weight[int(token_id)]]
    return EncryptedLMHeadState(
        rows=rows,
        vocab_size=int(weight.shape[0]),
        hidden_dim=int(weight.shape[1]),
    )


def decrypt_lm_head_state_to_model(
    state: EncryptedLMHeadState,
    lm_head: nn.Linear,
    backend: OpenFHECKKSBackend,
) -> None:
    if lm_head.weight.shape != (state.vocab_size, state.hidden_dim):
        raise ValueError(
            f"Encrypted state shape {(state.vocab_size, state.hidden_dim)} does not match "
            f"lm_head weight shape {tuple(lm_head.weight.shape)}"
        )
    with torch.no_grad():
        for token_id, row in state.rows.items():
            values = torch.tensor(
                [backend.decrypt_scalar(value) for value in row],
                dtype=lm_head.weight.dtype,
                device=lm_head.weight.device,
            )
            lm_head.weight[token_id].copy_(values)


def _encrypted_hidden_values(
    hidden_states: EncryptedTensor | torch.Tensor,
    backend: OpenFHECKKSBackend,
) -> tuple[list[list[CKKSArray]], tuple[int, int, int], str]:
    if isinstance(hidden_states, torch.Tensor):
        hidden_states = hidden_states.detach().cpu().double()
        if hidden_states.ndim != 3:
            raise ValueError(f"Expected hidden_states shape (batch, seqlen, dim), got {tuple(hidden_states.shape)}")
        encrypted = backend.encrypt_tensor_scalarwise(hidden_states)
        source = "plaintext_hidden_encrypted"
    else:
        encrypted = hidden_states
        source = "encrypted_hidden"
    if len(encrypted.shape) != 3:
        raise ValueError(f"Expected encrypted hidden shape (batch, seqlen, dim), got {encrypted.shape}")
    batch, seqlen, dim = encrypted.shape
    examples = []
    for b in range(batch):
        for t in range(seqlen):
            examples.append([encrypted.get(b, t, d) for d in range(dim)])
    return examples, (batch, seqlen, dim), source


def _enc_dot_plain(
    values: Sequence[CKKSArray],
    weight_row: torch.Tensor,
    backend: OpenFHECKKSBackend,
) -> CKKSArray:
    acc = None
    row = weight_row.detach().cpu().double()
    for value, coeff in zip(values, row):
        coeff_float = float(coeff)
        if coeff_float == 0.0:
            continue
        term = backend.mul_plain(value, coeff_float)
        acc = term if acc is None else backend.add(acc, term)
    return acc if acc is not None else backend.encrypt_scalar(0.0)


def _enc_dot_encrypted(
    values: Sequence[CKKSArray],
    weight_row: Sequence[CKKSArray],
    backend: OpenFHECKKSBackend,
) -> CKKSArray:
    acc = None
    for value, weight in zip(values, weight_row):
        term = backend.mul(value, weight)
        acc = term if acc is None else backend.add(acc, term)
    return acc if acc is not None else backend.encrypt_scalar(0.0)


def _enc_sum(values: Sequence[CKKSArray], backend: OpenFHECKKSBackend) -> CKKSArray:
    acc = None
    for value in values:
        acc = value if acc is None else backend.add(acc, value)
    return acc if acc is not None else backend.encrypt_scalar(0.0)


def train_client_assisted_lm_head_step(
    lm_head: nn.Linear,
    hidden_states: EncryptedTensor | torch.Tensor,
    labels: torch.Tensor,
    *,
    backend: OpenFHECKKSBackend,
    lr: float,
    candidate_token_ids: Sequence[int] | None = None,
) -> FHELMHeadTrainMetrics:
    if lm_head.bias is not None:
        raise NotImplementedError("FHE LM-head training currently supports bias=False")
    if lr <= 0:
        raise ValueError("lr must be positive")
    labels = labels.detach().long()
    examples, shape, hidden_source = _encrypted_hidden_values(hidden_states, backend)
    batch, seqlen, dim = shape
    if labels.shape != (batch, seqlen):
        raise ValueError(f"Expected labels shape {(batch, seqlen)}, got {tuple(labels.shape)}")
    flat_labels = labels.reshape(-1)
    candidates = _candidate_ids_from_labels(
        flat_labels,
        candidate_token_ids,
        vocab_size=lm_head.weight.shape[0],
    )
    num_examples = len(examples)
    loss_terms: list[CKKSArray] = []
    grads: dict[int, list[CKKSArray]] = {token_id: [] for token_id in candidates}

    for token_id in candidates:
        row_errors = []
        for example_idx, hidden in enumerate(examples):
            target = 1.0 if token_id == int(flat_labels[example_idx]) else 0.0
            logit = _enc_dot_plain(hidden, lm_head.weight[token_id], backend)
            error = backend.add_plain(logit, -target)
            row_errors.append(error)
            loss_terms.append(backend.mul_plain(backend.square(error), 0.5))
        for d in range(dim):
            terms = [backend.mul(row_errors[i], examples[i][d]) for i in range(num_examples)]
            grads[token_id].append(backend.mul_plain(_enc_sum(terms, backend), 1.0 / num_examples))

    loss = backend.decrypt_scalar(
        backend.mul_plain(_enc_sum(loss_terms, backend), 1.0 / num_examples)
    )
    with torch.no_grad():
        for token_id in candidates:
            grad = torch.tensor(
                [backend.decrypt_scalar(value) for value in grads[token_id]],
                dtype=lm_head.weight.dtype,
                device=lm_head.weight.device,
            )
            lm_head.weight[token_id].sub_(grad, alpha=lr)

    return FHELMHeadTrainMetrics(
        mode="client_assisted",
        loss=loss,
        candidate_token_ids=candidates,
        num_examples=num_examples,
        hidden_dim=dim,
        encrypted_weight_state=False,
        hidden_source=hidden_source,
    )


def train_fully_encrypted_lm_head_step(
    lm_head: nn.Linear,
    hidden_states: EncryptedTensor | torch.Tensor,
    labels: torch.Tensor,
    *,
    backend: OpenFHECKKSBackend,
    lr: float,
    candidate_token_ids: Sequence[int] | None = None,
    encrypted_state: EncryptedLMHeadState | None = None,
    decrypt_to_model: bool = True,
) -> tuple[FHELMHeadTrainMetrics, EncryptedLMHeadState]:
    if lm_head.bias is not None:
        raise NotImplementedError("FHE LM-head training currently supports bias=False")
    if lr <= 0:
        raise ValueError("lr must be positive")
    labels = labels.detach().long()
    examples, shape, hidden_source = _encrypted_hidden_values(hidden_states, backend)
    batch, seqlen, dim = shape
    if labels.shape != (batch, seqlen):
        raise ValueError(f"Expected labels shape {(batch, seqlen)}, got {tuple(labels.shape)}")
    flat_labels = labels.reshape(-1)
    candidates = _candidate_ids_from_labels(
        flat_labels,
        candidate_token_ids,
        vocab_size=lm_head.weight.shape[0],
    )
    if encrypted_state is None:
        encrypted_state = encrypt_lm_head_state(lm_head, candidates, backend)
    missing = sorted(set(candidates) - set(encrypted_state.rows))
    if missing:
        raise ValueError(f"Encrypted LM-head state is missing candidate rows: {missing}")
    if encrypted_state.hidden_dim != dim:
        raise ValueError(f"Encrypted hidden dim {dim} does not match state dim {encrypted_state.hidden_dim}")

    num_examples = len(examples)
    loss_terms: list[CKKSArray] = []
    updated_rows: dict[int, list[CKKSArray]] = {}
    for token_id in candidates:
        row_errors = []
        row = encrypted_state.rows[token_id]
        for example_idx, hidden in enumerate(examples):
            target = 1.0 if token_id == int(flat_labels[example_idx]) else 0.0
            logit = _enc_dot_encrypted(hidden, row, backend)
            error = backend.add_plain(logit, -target)
            row_errors.append(error)
            loss_terms.append(backend.mul_plain(backend.square(error), 0.5))
        updated_row = []
        for d in range(dim):
            terms = [backend.mul(row_errors[i], examples[i][d]) for i in range(num_examples)]
            grad = backend.mul_plain(_enc_sum(terms, backend), 1.0 / num_examples)
            updated_row.append(backend.sub(row[d], backend.mul_plain(grad, lr)))
        updated_rows[token_id] = updated_row

    encrypted_state = EncryptedLMHeadState(
        rows={**encrypted_state.rows, **updated_rows},
        vocab_size=encrypted_state.vocab_size,
        hidden_dim=encrypted_state.hidden_dim,
    )
    if decrypt_to_model:
        decrypt_lm_head_state_to_model(encrypted_state, lm_head, backend)

    loss = backend.decrypt_scalar(
        backend.mul_plain(_enc_sum(loss_terms, backend), 1.0 / num_examples)
    )
    metrics = FHELMHeadTrainMetrics(
        mode="fully_encrypted",
        loss=loss,
        candidate_token_ids=candidates,
        num_examples=num_examples,
        hidden_dim=dim,
        encrypted_weight_state=True,
        hidden_source=hidden_source,
    )
    return metrics, encrypted_state
