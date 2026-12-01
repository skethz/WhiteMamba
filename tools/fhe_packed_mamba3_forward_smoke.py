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
from mamba_ssm.fhe.plaintext_reference import FHEMamba3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test packed encrypted FHEMamba3 forward.")
    parser.add_argument("--seq-len", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=2)
    parser.add_argument("--d-state", type=int, default=2)
    parser.add_argument("--expand", type=int, default=1)
    parser.add_argument("--headdim", type=int, default=1)
    parser.add_argument("--ngroups", type=int, default=1)
    parser.add_argument("--rope-fraction", type=float, default=1.0)
    parser.add_argument("--mimo", action="store_true")
    parser.add_argument("--mimo-rank", type=int, default=2)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=30)
    parser.add_argument("--report-json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    module = FHEMamba3(
        d_model=args.d_model,
        d_state=args.d_state,
        expand=args.expand,
        headdim=args.headdim,
        ngroups=args.ngroups,
        rope_fraction=args.rope_fraction,
        is_mimo=args.mimo,
        mimo_rank=args.mimo_rank,
        fhe_cfg={"enabled": True},
    ).double()
    with torch.no_grad():
        for param in module.parameters():
            param.uniform_(-0.1, 0.1)

    hidden = 0.1 * torch.randn(args.seq_len, args.d_model, dtype=torch.float64)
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
    start = time.perf_counter()
    encrypted = module.forward_packed_encrypted(hidden, backend)
    elapsed = time.perf_counter() - start
    decrypted = decrypt_packed_tensor(encrypted, backend)
    plain = module(hidden.unsqueeze(0)).squeeze(0)
    err = (decrypted - plain).abs()
    payload = {
        "seq_len": args.seq_len,
        "d_model": args.d_model,
        "d_state": args.d_state,
        "headdim": args.headdim,
        "mimo": args.mimo,
        "shape": list(encrypted.shape),
        "chunk_size": encrypted.chunk_size,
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
