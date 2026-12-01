#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.packed_ops import decrypt_packed_tensor
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test packed encrypted LM head logits.")
    parser.add_argument("checkpoint")
    parser.add_argument("--input-ids", required=True, help="Comma-separated token ids")
    parser.add_argument("--num-last-token", type=int, default=1)
    parser.add_argument("--max-output-features", type=int, default=16)
    parser.add_argument("--output-chunk-size", type=int, default=None)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=6)
    parser.add_argument("--report-json", default=None)
    return parser.parse_args()


def _parse_input_ids(value: str) -> torch.Tensor:
    ids = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not ids:
        raise ValueError("--input-ids must contain at least one token id")
    return torch.tensor([ids], dtype=torch.long)


def main() -> None:
    args = parse_args()
    model = MambaLMHeadModel.from_pretrained(args.checkpoint, device="cpu").double().eval()
    input_ids = _parse_input_ids(args.input_ids)
    backend = OpenFHECKKSBackend(
        FHEConfig(
            enabled=True,
            multiplicative_depth_budget=args.multiplicative_depth_budget,
            scale_bits=args.scale_bits,
            slot_count=args.slot_count,
            simulate_when_openfhe_missing=args.simulate,
            force_simulation=args.simulate,
        )
    )
    with torch.no_grad():
        hidden = model.backbone(input_ids).detach().cpu().double()[0, -args.num_last_token]
        plain = model.lm_head(hidden).detach().cpu().double()
    start = time.perf_counter()
    encrypted = model.forward_packed_encrypted_lm_head(
        hidden,
        backend,
        max_output_features=args.max_output_features,
        output_chunk_size=args.output_chunk_size,
    )
    elapsed = time.perf_counter() - start
    decrypted = decrypt_packed_tensor(encrypted, backend)
    plain = plain[: decrypted.numel()]
    error = (decrypted - plain).abs()
    payload = {
        "checkpoint": args.checkpoint,
        "input_ids": input_ids.tolist(),
        "encrypted_shape": list(encrypted.shape),
        "chunk_size": encrypted.chunk_size,
        "chunks": len(encrypted.chunks),
        "simulated": backend.is_simulated,
        "elapsed_seconds": elapsed,
        "max_abs_error": float(error.max().item()),
        "mean_abs_error": float(error.mean().item()),
    }
    text = json.dumps(payload, indent=2)
    if args.report_json:
        path = Path(args.report_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
