#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from mamba_ssm.fhe import FHEConfig, plaintext_lm_head_candidate_train_step
from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def parse_ids(text: str) -> torch.Tensor:
    rows = []
    for row in text.split(";"):
        values = [int(value) for value in row.split(",") if value.strip()]
        if values:
            rows.append(values)
    if not rows:
        raise ValueError("token id list is empty")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("all token id rows must have the same length")
    return torch.tensor(rows, dtype=torch.long)


def parse_candidate_ids(text: str | None) -> list[int] | None:
    if text is None:
        return None
    return [int(value) for value in text.split(",") if value.strip()]


def make_tiny_mamba2(mode: int, seed: int) -> MambaLMHeadModel:
    torch.manual_seed(seed)
    config = make_fhe_mamba_config(
        MambaConfig(
            d_model=8,
            n_layer=1,
            vocab_size=32,
            ssm_cfg={
                "layer": "Mamba2",
                "d_state": 2,
                "d_conv": 2,
                "expand": 1,
                "headdim": 1,
                "d_ssm": 8,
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
            param.uniform_(-0.03, 0.03)
        model.backbone.norm_f.weight.fill_(1.0)
        model.backbone.norm_f.bias.zero_()
        model.backbone.layers[0].norm.weight.fill_(1.0)
        model.backbone.layers[0].norm.bias.zero_()
    return model


def max_row_error(a: torch.Tensor, b: torch.Tensor, rows: list[int]) -> float:
    return float((a[rows].detach().double() - b[rows].detach().double()).abs().max())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare plaintext, client-assisted FHE, and fully encrypted FHE "
            "candidate LM-head training on a real Mamba2 LM surface."
        )
    )
    parser.add_argument("--input-ids", default="1,2,3,4")
    parser.add_argument("--labels", default=None)
    parser.add_argument("--candidate-token-ids", default=None)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=40)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--report-json", type=Path)
    args = parser.parse_args()

    input_ids = parse_ids(args.input_ids)
    labels = parse_ids(args.labels) if args.labels is not None else input_ids[:, 1:]
    model_input_ids = input_ids if args.labels is not None else input_ids[:, :-1]
    candidates = parse_candidate_ids(args.candidate_token_ids)

    base = make_tiny_mamba2(mode=2, seed=args.seed)
    client = copy.deepcopy(base)
    fully = copy.deepcopy(base)
    with torch.no_grad():
        hidden = base.backbone(model_input_ids).detach().double()

    backend = OpenFHECKKSBackend(
        FHEConfig(
            mode=2,
            force_simulation=args.simulate,
            simulate_when_openfhe_missing=args.simulate,
            scale_bits=args.scale_bits,
            multiplicative_depth_budget=args.multiplicative_depth_budget,
            slot_count=args.slot_count,
        )
    )

    plain_metrics = plaintext_lm_head_candidate_train_step(
        base.lm_head,
        hidden,
        labels,
        lr=args.lr,
        candidate_token_ids=candidates,
    )
    client_metrics = client.train_encrypted_batch(
        hidden_states=hidden,
        labels=labels,
        backend=backend,
        lr=args.lr,
        candidate_token_ids=candidates,
        update_mode="client_assisted",
    )
    fully_metrics, state = fully.train_encrypted_batch(
        hidden_states=hidden,
        labels=labels,
        backend=backend,
        lr=args.lr,
        candidate_token_ids=candidates,
        update_mode="fully_encrypted",
        decrypt_fully_encrypted_to_model=True,
    )
    rows = plain_metrics.candidate_token_ids
    client_error = max_row_error(base.lm_head.weight, client.lm_head.weight, rows)
    fully_error = max_row_error(base.lm_head.weight, fully.lm_head.weight, rows)
    report = {
        "passed": client_error <= args.atol and fully_error <= args.atol,
        "client_row_max_abs_error": client_error,
        "fully_row_max_abs_error": fully_error,
        "plaintext": plain_metrics.to_dict(),
        "client_assisted_fhe": client_metrics.to_dict(),
        "fully_encrypted_fhe": fully_metrics.to_dict(),
        "encrypted_state_rows": state.candidate_token_ids,
        "ckks": {"simulated": backend.is_simulated},
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(text + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
