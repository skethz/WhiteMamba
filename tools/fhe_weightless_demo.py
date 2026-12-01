#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
from mamba_ssm.fhe.validation import estimate_packed_fhe_cost, validate_packed_encrypted_logits
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a tiny weightless FHEMamba model and validate packed encrypted logits."
    )
    parser.add_argument("--input-ids", default="1", help="Comma-separated token ids, e.g. 1,2")
    parser.add_argument("--d-model", type=int, default=1)
    parser.add_argument("--d-state", type=int, default=1)
    parser.add_argument("--d-conv", type=int, default=1)
    parser.add_argument("--n-layer", type=int, default=1)
    parser.add_argument("--vocab-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--param-scale", type=float, default=0.05)
    parser.add_argument("--max-output-features", type=int, default=None)
    parser.add_argument("--num-last-tokens", type=int, default=1)
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=30)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--top-k", type=int, default=4)
    return parser.parse_args()


def _parse_input_ids(value: str) -> torch.Tensor:
    ids = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not ids:
        raise ValueError("--input-ids must contain at least one token id")
    return torch.tensor([ids], dtype=torch.long)


def _build_model(args: argparse.Namespace) -> MambaLMHeadModel:
    if args.d_model < 1 or args.d_state < 1 or args.d_conv < 1 or args.n_layer < 1:
        raise ValueError("model dimensions must be positive")
    if args.vocab_size < 2:
        raise ValueError("--vocab-size must be at least 2")
    torch.manual_seed(args.seed)
    config = make_fhe_mamba_config(
        MambaConfig(
            d_model=args.d_model,
            n_layer=args.n_layer,
            vocab_size=args.vocab_size,
            ssm_cfg={
                "layer": "WeightlessMamba",
                "d_state": args.d_state,
                "d_conv": args.d_conv,
            },
            d_intermediate=0,
            rms_norm=True,
            fused_add_norm=False,
            pad_vocab_size_multiple=1,
        )
    )
    model = MambaLMHeadModel(config).double().eval()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-args.param_scale, args.param_scale)
        for layer in model.backbone.layers:
            layer.norm.weight.fill_(1.0)
            layer.norm.bias.zero_()
        model.backbone.norm_f.weight.fill_(1.0)
        model.backbone.norm_f.bias.zero_()
    return model


def _mixer_summary(model: MambaLMHeadModel) -> dict[str, object]:
    mixers = [layer.mixer for layer in model.backbone.layers]
    return {
        "type": type(mixers[0]).__name__ if mixers else None,
        "count": len(mixers),
        "trainable_parameters": sum(param.numel() for mixer in mixers for param in mixer.parameters()),
        "buffer_names": sorted({name for mixer in mixers for name, _ in mixer.named_buffers()}),
    }


def main() -> None:
    args = parse_args()
    input_ids = _parse_input_ids(args.input_ids)
    if int(input_ids.max().item()) >= args.vocab_size or int(input_ids.min().item()) < 0:
        raise ValueError("--input-ids must be inside the configured vocabulary")
    model = _build_model(args)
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
        "passed": result.passed,
        "result": result.to_dict(),
        "cost_estimate": estimate_packed_fhe_cost(
            model,
            input_ids,
            num_last_tokens=args.num_last_tokens,
            max_output_features=args.max_output_features,
        ).to_dict(),
        "weightless_mixer": _mixer_summary(model),
        "ckks": {
            "scale_bits": args.scale_bits,
            "multiplicative_depth_budget": args.multiplicative_depth_budget,
            "slot_count": args.slot_count,
            "simulated": backend.is_simulated,
        },
    }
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
