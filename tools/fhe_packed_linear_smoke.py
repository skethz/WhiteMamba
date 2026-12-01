#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.packed_ops import encrypt_packed_tensor, packed_linear


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test packed CKKS plaintext-weight linear.")
    parser.add_argument("--in-features", type=int, default=8)
    parser.add_argument("--out-features", type=int, default=4)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=6)
    parser.add_argument("--report-json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    x = 0.1 * torch.randn(args.in_features, generator=generator, dtype=torch.float64)
    weight = 0.1 * torch.randn(args.out_features, args.in_features, generator=generator, dtype=torch.float64)
    bias = 0.01 * torch.randn(args.out_features, generator=generator, dtype=torch.float64)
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
    encrypted = encrypt_packed_tensor(x, backend)
    start = time.perf_counter()
    encrypted_y = packed_linear(encrypted, weight, bias, backend)
    elapsed = time.perf_counter() - start
    y = backend.decrypt_tensor_scalarwise(encrypted_y)
    plain = weight @ x + bias
    err = (y - plain).abs()
    payload = {
        "in_features": args.in_features,
        "out_features": args.out_features,
        "slot_count": args.slot_count,
        "chunks": len(encrypted.chunks),
        "simulated": backend.is_simulated,
        "elapsed_seconds": elapsed,
        "max_abs_error": float(err.max().item()),
        "mean_abs_error": float(err.mean().item()),
    }
    text = json.dumps(payload, indent=2)
    if args.report_json:
        path = Path(args.report_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
