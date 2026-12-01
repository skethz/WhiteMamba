#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mamba_ssm.fhe import FHEConfig
from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.toy_training import ToyMamba2TrainConfig, compare_toy_mamba2_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a scalar toy Mamba2 with plaintext SGD, client-assisted FHE SGD, "
            "and fully encrypted FHE SGD, then compare the final parameters."
        )
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--fhe-mode", type=int, choices=(2, 3), default=2)
    parser.add_argument("--simulate", action="store_true", help="Force plaintext CKKS simulation.")
    parser.add_argument(
        "--simulate-when-openfhe-missing",
        action="store_true",
        help="Use plaintext CKKS simulation if OpenFHE Python bindings are unavailable.",
    )
    parser.add_argument("--scale-bits", type=int, default=40)
    parser.add_argument("--multiplicative-depth-budget", type=int, default=80)
    parser.add_argument("--slot-count", type=int, default=1)
    parser.add_argument("--report-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_cfg = ToyMamba2TrainConfig(steps=args.steps, lr=args.lr)
    fhe_config = FHEConfig(
        mode=args.fhe_mode,
        scale_bits=args.scale_bits,
        multiplicative_depth_budget=args.multiplicative_depth_budget,
        slot_count=args.slot_count,
        force_simulation=args.simulate,
        simulate_when_openfhe_missing=args.simulate or args.simulate_when_openfhe_missing,
    )
    backend_probe = OpenFHECKKSBackend(fhe_config)
    comparison = compare_toy_mamba2_training(
        train_cfg,
        fhe_config=fhe_config,
        atol=args.atol,
    )
    report = comparison.to_dict()
    report["train_config"] = train_cfg.to_dict()
    report["fhe_config"] = fhe_config.to_dict()
    report["ckks"] = {"simulated": backend_probe.is_simulated}

    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(text + "\n", encoding="utf-8")
    if not comparison.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
