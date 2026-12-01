#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mamba_ssm.fhe.pretrained import load_fhe_mamba_from_pretrained


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Partially import an official Mamba checkpoint into an FHEMamba model."
    )
    parser.add_argument("pretrained_model", help="Hugging Face model id or local pretrained directory")
    parser.add_argument("output_dir", help="Directory where the FHEMamba checkpoint will be saved")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--layer", choices=["Mamba1", "Mamba2", "Mamba3"], default=None)
    parser.add_argument(
        "--fhe-mode",
        type=int,
        choices=[0, 1, 2, 3],
        default=1,
        help="0=plain, 1=FHE inference, 2=FHE training, 3=FHE training+inference",
    )
    parser.add_argument("--report-json", default=None, help="Optional path for a JSON import report")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ssm_cfg_overrides = {"layer": args.layer} if args.layer is not None else None
    model, report = load_fhe_mamba_from_pretrained(
        args.pretrained_model,
        fhe_mode=args.fhe_mode,
        ssm_cfg_overrides=ssm_cfg_overrides,
        device=args.device,
        dtype=DTYPES[args.dtype] if args.dtype is not None else None,
    )
    output_dir = Path(args.output_dir)
    model.save_pretrained(output_dir)

    report_path = Path(args.report_json) if args.report_json else output_dir / "fhe_pretrained_import_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(report.format_summary())
    print(f"Saved FHEMamba checkpoint to {output_dir}")
    print(f"Saved import report to {report_path}")


if __name__ == "__main__":
    main()
