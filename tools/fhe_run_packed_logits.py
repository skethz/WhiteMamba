#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.plaintext_reference import FHEMamba2, FHEMamba3, FHEWeightlessMamba
from mamba_ssm.fhe.validation import estimate_packed_fhe_cost, validate_packed_encrypted_logits
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run packed encrypted hidden-to-logits inference for an FHEMamba checkpoint."
    )
    parser.add_argument("checkpoint", help="FHEMamba checkpoint directory")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input-ids", help="Comma-separated token ids, e.g. 1,2,3")
    input_group.add_argument("--prompt", help="Text prompt to tokenize before encrypted hidden-to-logits inference")
    parser.add_argument("--tokenizer", default=None, help="Tokenizer id/directory for --prompt; defaults to checkpoint")
    parser.add_argument("--add-special-tokens", action="store_true")
    parser.add_argument("--max-prompt-tokens", type=int, default=None)
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--num-last-tokens", type=int, default=1)
    parser.add_argument("--max-output-features", type=int, default=None)
    parser.add_argument("--max-d-model", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=4)
    parser.add_argument("--max-vocab-output", type=int, default=32)
    parser.add_argument("--allow-large-model", action="store_true")
    parser.add_argument("--max-state-terms", type=int, default=50_000)
    parser.add_argument("--allow-high-cost", action="store_true")
    parser.add_argument("--cost-only", action="store_true")
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=30)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def _parse_input_ids(value: str) -> torch.Tensor:
    ids = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not ids:
        raise ValueError("--input-ids must contain at least one token id")
    return torch.tensor([ids], dtype=torch.long)


def _tokenize_prompt(args: argparse.Namespace) -> torch.Tensor:
    from transformers import AutoTokenizer

    tokenizer_name = args.tokenizer or args.checkpoint
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    encoded = tokenizer(
        args.prompt,
        add_special_tokens=args.add_special_tokens,
        return_tensors="pt",
    ).input_ids
    if encoded.numel() == 0:
        raise ValueError("--prompt produced zero tokens")
    if args.max_prompt_tokens is not None:
        max_tokens = int(args.max_prompt_tokens)
        if max_tokens < 1:
            raise ValueError("--max-prompt-tokens must be positive")
        encoded = encoded[:, -max_tokens:]
    return encoded.long()


def _resolve_input_ids(args: argparse.Namespace) -> tuple[torch.Tensor, dict[str, object]]:
    if args.input_ids is not None:
        return _parse_input_ids(args.input_ids), {"kind": "input_ids"}
    tokenized = _tokenize_prompt(args)
    return tokenized, {
        "kind": "prompt",
        "tokenizer": args.tokenizer or args.checkpoint,
        "add_special_tokens": bool(args.add_special_tokens),
        "max_prompt_tokens": args.max_prompt_tokens,
        "prompt_length_chars": len(args.prompt),
    }


def _check_model_guardrails(model: MambaLMHeadModel, input_ids: torch.Tensor, args: argparse.Namespace) -> None:
    FHEConfig.from_any(model.config.fhe_cfg).require_inference_enabled()
    seq_len = input_ids.shape[1]
    d_model = int(model.config.d_model)
    if not args.allow_large_model and d_model > args.max_d_model:
        raise ValueError(
            f"d_model={d_model} exceeds max_d_model={args.max_d_model}. "
            "Use --allow-large-model only for controlled packed FHE experiments."
        )
    if not args.allow_large_model and seq_len > args.max_seq_len:
        raise ValueError(
            f"seq_len={seq_len} exceeds max_seq_len={args.max_seq_len}. "
            "Use --allow-large-model only for controlled packed FHE experiments."
        )
    requested_outputs = (
        int(args.max_output_features)
        if args.max_output_features is not None
        else int(model.lm_head.weight.shape[0])
    )
    if not args.allow_large_model and requested_outputs > args.max_vocab_output:
        raise ValueError(
            f"requested output features={requested_outputs} exceeds max_vocab_output={args.max_vocab_output}. "
            "Set --max-output-features for a bounded demo or use --allow-large-model."
        )

    for index, layer in enumerate(model.backbone.layers):
        if getattr(layer, "mlp", None) is not None:
            raise ValueError("Packed encrypted hidden-to-logits currently requires d_intermediate=0")
        mixer = getattr(layer, "mixer", None)
        if not isinstance(mixer, (FHEMamba2, FHEMamba3, FHEWeightlessMamba)):
            raise ValueError(
                f"Layer {index} uses {type(mixer).__name__}; packed encrypted model-level inference "
                "currently supports FHEMamba2, FHEMamba3, and FHEWeightlessMamba blocks."
            )


def _check_cost_guardrails(cost_estimate: dict[str, object], args: argparse.Namespace) -> None:
    state_terms = int(cost_estimate["recurrence_state_terms"])
    if args.max_state_terms < 0:
        raise ValueError("--max-state-terms must be non-negative")
    if not args.allow_high_cost and state_terms > args.max_state_terms:
        raise ValueError(
            f"packed FHE recurrence_state_terms={state_terms} exceeds "
            f"max_state_terms={args.max_state_terms}. Use --cost-only to inspect the estimate, "
            "increase --max-state-terms for bounded experiments, or pass --allow-high-cost only "
            "when you intentionally want to run this large encrypted recurrence."
        )


def main() -> None:
    args = parse_args()
    model = MambaLMHeadModel.from_pretrained(args.checkpoint, device="cpu").double().eval()
    input_ids, input_source = _resolve_input_ids(args)
    _check_model_guardrails(model, input_ids, args)
    model_fhe_cfg = FHEConfig.from_any(model.config.fhe_cfg)
    cost_estimate = estimate_packed_fhe_cost(
        model,
        input_ids,
        num_last_tokens=args.num_last_tokens,
        max_output_features=args.max_output_features,
    ).to_dict()

    payload_base = {
        "checkpoint": args.checkpoint,
        "input_source": input_source,
        "cost_estimate": cost_estimate,
        "ckks": {
            "scale_bits": args.scale_bits,
            "multiplicative_depth_budget": args.multiplicative_depth_budget,
            "slot_count": args.slot_count,
        },
        "limits": {
            "fhe_mode": model_fhe_cfg.mode,
            "fhe_training": model_fhe_cfg.fhe_training,
            "fhe_inference": model_fhe_cfg.fhe_inference,
            "batch_size": 1,
            "privacy_boundary": "hidden_embeddings",
            "encrypted_training": False,
            "packed_blocks": ["FHEMamba2", "FHEMamba3", "FHEWeightlessMamba"],
            "max_state_terms": args.max_state_terms,
            "allow_high_cost": bool(args.allow_high_cost),
        },
    }

    if args.cost_only:
        payload = {
            **payload_base,
            "passed": None,
            "result": None,
        }
        text = json.dumps(payload, indent=2)
        if args.report_json:
            path = Path(args.report_json)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        print(text)
        return

    _check_cost_guardrails(cost_estimate, args)

    backend = OpenFHECKKSBackend(
        FHEConfig(
            enabled=True,
            scale_bits=args.scale_bits,
            multiplicative_depth_budget=args.multiplicative_depth_budget,
            slot_count=args.slot_count,
            simulate_when_openfhe_missing=args.simulate,
            force_simulation=args.simulate,
        )
    )
    result = validate_packed_encrypted_logits(
        model,
        input_ids,
        backend,
        num_last_tokens=args.num_last_tokens,
        max_output_features=args.max_output_features,
        rtol=args.rtol,
        atol=args.atol,
        top_k=args.top_k,
    )
    payload = {
        **payload_base,
        "passed": result.passed,
        "result": result.to_dict(),
    }
    payload["limits"]["privacy_boundary"] = result.privacy_boundary
    text = json.dumps(payload, indent=2)
    if args.report_json:
        path = Path(args.report_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text)
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
