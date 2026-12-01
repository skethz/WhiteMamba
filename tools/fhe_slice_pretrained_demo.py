#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mamba_ssm.fhe.pretrained import (
    copy_sliced_fhe_mamba2_weights,
    make_sliced_fhe_mamba2_config,
)
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Slice a full FHEMamba2 checkpoint into a tiny pretrained-derived FHE demo checkpoint."
    )
    parser.add_argument("source_checkpoint")
    parser.add_argument("output_dir")
    parser.add_argument("--d-model", type=int, default=1)
    parser.add_argument("--n-layer", type=int, default=1)
    parser.add_argument("--vocab-size", type=int, default=4)
    parser.add_argument("--d-state", type=int, default=1)
    parser.add_argument("--d-conv", type=int, default=1)
    parser.add_argument("--expand", type=int, default=1)
    parser.add_argument("--headdim", type=int, default=1)
    parser.add_argument("--d-ssm", type=int, default=None)
    parser.add_argument("--ngroups", type=int, default=1)
    parser.add_argument("--parameter-clamp", type=float, default=0.05)
    parser.add_argument("--report-json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = MambaLMHeadModel.from_pretrained(args.source_checkpoint, device="cpu", dtype=torch.float32).eval()
    config = make_sliced_fhe_mamba2_config(
        source.config,
        d_model=args.d_model,
        n_layer=args.n_layer,
        vocab_size=args.vocab_size,
        d_state=args.d_state,
        d_conv=args.d_conv,
        expand=args.expand,
        headdim=args.headdim,
        d_ssm=args.d_ssm,
        ngroups=args.ngroups,
    )
    target = MambaLMHeadModel(config, device="cpu", dtype=torch.float32).eval()
    report = copy_sliced_fhe_mamba2_weights(target, source)
    if args.parameter_clamp is not None:
        if args.parameter_clamp <= 0:
            raise ValueError("--parameter-clamp must be positive")
        with torch.no_grad():
            for param in target.parameters():
                param.clamp_(min=-args.parameter_clamp, max=args.parameter_clamp)
        report["parameter_clamp"] = args.parameter_clamp

    output_dir = Path(args.output_dir)
    target.save_pretrained(output_dir)
    report_path = Path(args.report_json) if args.report_json else output_dir / "sliced_pretrained_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved sliced FHEMamba2 checkpoint to {output_dir}")
    print(f"Saved slice report to {report_path}")


if __name__ == "__main__":
    main()
