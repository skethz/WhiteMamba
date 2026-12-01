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
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test packed encrypted hidden-to-logits FHEMamba.")
    parser.add_argument("--layer", choices=["Mamba2", "Mamba3SISO", "Mamba3MIMO"], default="Mamba2")
    parser.add_argument("--seq-len", type=int, default=2)
    parser.add_argument("--num-last-tokens", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=2)
    parser.add_argument("--d-state", type=int, default=1)
    parser.add_argument("--d-conv", type=int, default=2)
    parser.add_argument("--d-ssm", type=int, default=None)
    parser.add_argument("--vocab-size", type=int, default=8)
    parser.add_argument("--max-output-features", type=int, default=None)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=30)
    parser.add_argument("--report-json", default=None)
    return parser.parse_args()


def _ssm_cfg(args: argparse.Namespace) -> dict:
    if args.layer == "Mamba2":
        return {
            "layer": "Mamba2",
            "d_state": args.d_state,
            "d_conv": args.d_conv,
            "expand": 1,
            "headdim": 1,
            "d_ssm": args.d_model if args.d_ssm is None else args.d_ssm,
            "ngroups": 1,
            "rmsnorm": True,
        }
    return {
        "layer": "Mamba3",
        "d_state": max(2, args.d_state),
        "expand": 1,
        "headdim": 1,
        "ngroups": 1,
        "rope_fraction": 1.0,
        "is_mimo": args.layer == "Mamba3MIMO",
        "mimo_rank": 2,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    config = make_fhe_mamba_config(
        MambaConfig(
            d_model=args.d_model,
            n_layer=1,
            vocab_size=args.vocab_size,
            ssm_cfg=_ssm_cfg(args),
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=1,
        )
    )
    model = MambaLMHeadModel(config).double()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.05, 0.05)
        model.backbone.norm_f.weight.fill_(1.0)
        model.backbone.norm_f.bias.zero_()
        model.backbone.layers[0].norm.weight.fill_(1.0)
        model.backbone.layers[0].norm.bias.zero_()

    input_ids = (torch.arange(args.seq_len, dtype=torch.long) % args.vocab_size).unsqueeze(0)
    hidden = model.embed_input_ids_for_encryption(input_ids).squeeze(0)
    plain = model(input_ids, num_last_tokens=args.num_last_tokens).logits.detach().double().squeeze(0)
    if args.max_output_features is not None:
        plain = plain[:, : args.max_output_features]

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
    encrypted = model.forward_packed_encrypted_hidden(
        hidden,
        backend,
        num_last_tokens=args.num_last_tokens,
        max_output_features=args.max_output_features,
    )
    elapsed = time.perf_counter() - start
    decrypted = decrypt_packed_tensor(encrypted, backend)
    err = (decrypted - plain).abs()
    payload = {
        "layer": args.layer,
        "seq_len": args.seq_len,
        "num_last_tokens": args.num_last_tokens,
        "d_model": args.d_model,
        "vocab_size": args.vocab_size,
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
