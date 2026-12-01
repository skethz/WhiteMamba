#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run encrypted hidden-to-logits inference for an FHEMamba checkpoint."
    )
    parser.add_argument("checkpoint", help="FHEMamba checkpoint directory")
    parser.add_argument("--input-ids", required=True, help="Comma-separated token ids, e.g. 1,2,3")
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--num-last-tokens", type=int, default=1)
    parser.add_argument("--max-output-features", type=int, default=None)
    parser.add_argument("--max-d-model", type=int, default=8)
    parser.add_argument("--allow-large-scalar", action="store_true")
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=16)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def _parse_input_ids(value: str) -> torch.Tensor:
    ids = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not ids:
        raise ValueError("--input-ids must contain at least one token id")
    return torch.tensor([ids], dtype=torch.long)


def main() -> None:
    args = parse_args()
    model = MambaLMHeadModel.from_pretrained(args.checkpoint, device="cpu").double().eval()
    if model.config.d_model > args.max_d_model and not args.allow_large_scalar:
        raise ValueError(
            f"d_model={model.config.d_model} exceeds max_d_model={args.max_d_model}. "
            "The current implementation is scalar CKKS; use --allow-large-scalar only for "
            "controlled experiments, or implement packed kernels for production scale."
        )
    input_ids = _parse_input_ids(args.input_ids)
    fhe_cfg = FHEConfig(
        enabled=True,
        scale_bits=args.scale_bits,
        multiplicative_depth_budget=args.multiplicative_depth_budget,
        slot_count=args.slot_count,
        simulate_when_openfhe_missing=args.simulate,
        force_simulation=args.simulate,
    )
    backend = OpenFHECKKSBackend(fhe_cfg)
    with torch.no_grad():
        hidden = model.embed_input_ids_for_encryption(input_ids).double()
        plain_logits = model(input_ids, num_last_tokens=args.num_last_tokens).logits.detach().cpu().double()

    start = time.perf_counter()
    encrypted_logits = model.forward_encrypted_hidden(
        hidden,
        backend,
        num_last_tokens=args.num_last_tokens,
        max_output_features=args.max_output_features,
    )
    elapsed = time.perf_counter() - start
    decrypted = backend.decrypt_tensor_scalarwise(encrypted_logits).detach().cpu().double()
    plain_cmp = plain_logits[..., : decrypted.shape[-1]]
    error = (decrypted - plain_cmp).abs()
    top_k = min(args.top_k, decrypted.shape[-1])
    top_values, top_indices = torch.topk(decrypted.reshape(-1, decrypted.shape[-1])[-1], top_k)
    payload = {
        "checkpoint": args.checkpoint,
        "input_ids": input_ids.tolist(),
        "encrypted_shape": list(encrypted_logits.shape),
        "simulated": backend.is_simulated,
        "elapsed_seconds": elapsed,
        "max_abs_error": float(error.max().item()),
        "mean_abs_error": float(error.mean().item()),
        "top_indices": top_indices.tolist(),
        "top_values": [float(v) for v in top_values],
        "ckks": {
            "scale_bits": args.scale_bits,
            "multiplicative_depth_budget": args.multiplicative_depth_budget,
            "slot_count": args.slot_count,
        },
    }
    text = json.dumps(payload, indent=2)
    if args.report_json:
        path = Path(args.report_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
