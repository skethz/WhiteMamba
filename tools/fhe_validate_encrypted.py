#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.validation import results_passed, validate_model_mamba1_mixers
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate trained FHEMamba1 mixers by comparing encrypted and plaintext forward passes."
    )
    parser.add_argument("checkpoint", help="FHEMamba checkpoint directory")
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=1)
    parser.add_argument("--sample-scale", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--max-d-model", type=int, default=8)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=16)
    parser.add_argument("--slot-count", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = MambaLMHeadModel.from_pretrained(args.checkpoint, device="cpu")
    fhe_cfg = FHEConfig(
        enabled=True,
        scale_bits=args.scale_bits,
        multiplicative_depth_budget=args.multiplicative_depth_budget,
        slot_count=args.slot_count,
        simulate_when_openfhe_missing=args.simulate,
        force_simulation=args.simulate,
    )
    results = validate_model_mamba1_mixers(
        model,
        fhe_cfg=fhe_cfg,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        sample_scale=args.sample_scale,
        seed=args.seed,
        rtol=args.rtol,
        atol=args.atol,
        max_d_model=args.max_d_model,
    )
    payload = {
        "passed": results_passed(results),
        "results": [item.to_dict() for item in results],
    }
    text = json.dumps(payload, indent=2)
    if args.report_json:
        path = Path(args.report_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text)
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
