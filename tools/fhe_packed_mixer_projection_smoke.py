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
from mamba_ssm.fhe.plaintext_reference import FHEMamba2, FHEMamba3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test packed FHEMamba mixer projections.")
    parser.add_argument("--layer", choices=["Mamba2", "Mamba3SISO", "Mamba3MIMO"], default="Mamba2")
    parser.add_argument("--d-model", type=int, default=4)
    parser.add_argument("--d-state", type=int, default=2)
    parser.add_argument("--headdim", type=int, default=2)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--output-chunk-size", type=int, default=4)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=6)
    parser.add_argument("--report-json", default=None)
    return parser.parse_args()


def _module(args):
    torch.manual_seed(args.seed)
    if args.layer == "Mamba2":
        module = FHEMamba2(
            d_model=args.d_model,
            d_state=args.d_state,
            d_conv=1,
            expand=1,
            headdim=args.headdim,
            ngroups=1,
            bias=True,
            fhe_cfg={"enabled": True},
        ).double()
    else:
        module = FHEMamba3(
            d_model=args.d_model,
            d_state=args.d_state,
            expand=1,
            headdim=args.headdim,
            ngroups=1,
            rope_fraction=1.0,
            is_mimo=args.layer == "Mamba3MIMO",
            mimo_rank=2,
            fhe_cfg={"enabled": True},
        ).double()
    with torch.no_grad():
        for param in module.parameters():
            param.uniform_(-0.1, 0.1)
    return module


def main() -> None:
    args = parse_args()
    module = _module(args)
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
    hidden = 0.1 * torch.randn(module.d_model, dtype=torch.float64)
    start = time.perf_counter()
    encrypted = module.in_proj_packed_encrypted(
        hidden,
        backend,
        output_chunk_size=args.output_chunk_size,
    )
    elapsed = time.perf_counter() - start
    decrypted = decrypt_packed_tensor(encrypted, backend)
    plain = module.in_proj(hidden)
    err = (decrypted - plain).abs()
    payload = {
        "layer": args.layer,
        "projection": "in_proj",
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
