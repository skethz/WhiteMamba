#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.packed_ops import (
    decrypt_packed_tensor,
    encrypt_packed_tensor,
    packed_depthwise_causal_conv1d,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test packed encrypted depthwise causal conv1d.")
    parser.add_argument("--seq-len", type=int, default=3)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--kernel-size", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--apply-silu", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=10)
    parser.add_argument("--report-json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    x = 0.1 * torch.randn(args.seq_len, args.channels, generator=generator, dtype=torch.float64)
    weight = 0.1 * torch.randn(args.channels, 1, args.kernel_size, generator=generator, dtype=torch.float64)
    bias = 0.01 * torch.randn(args.channels, generator=generator, dtype=torch.float64)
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
    encrypted = encrypt_packed_tensor(x, backend, chunk_size=args.chunk_size)
    start = time.perf_counter()
    encrypted_y = packed_depthwise_causal_conv1d(
        encrypted,
        weight,
        bias,
        backend,
        apply_silu=args.apply_silu,
    )
    elapsed = time.perf_counter() - start
    y = decrypt_packed_tensor(encrypted_y, backend)
    plain = torch.nn.functional.conv1d(
        x.T.unsqueeze(0),
        weight,
        bias=bias,
        groups=args.channels,
        padding=args.kernel_size - 1,
    ).squeeze(0).T[: args.seq_len]
    if args.apply_silu:
        plain = 0.5 * plain + 0.25 * plain * plain
    err = (y - plain).abs()
    payload = {
        "seq_len": args.seq_len,
        "channels": args.channels,
        "kernel_size": args.kernel_size,
        "shape": list(encrypted_y.shape),
        "chunk_size": encrypted_y.chunk_size,
        "chunks": len(encrypted_y.chunks),
        "simulated": backend.is_simulated,
        "apply_silu": args.apply_silu,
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
