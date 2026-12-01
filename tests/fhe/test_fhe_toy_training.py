import json
import subprocess
import sys

import pytest

from mamba_ssm.fhe import FHEConfig
from mamba_ssm.fhe.toy_training import (
    ToyMamba2TrainConfig,
    compare_toy_mamba2_training,
    default_toy_mamba2_parameters,
    train_client_assisted_fhe_toy_mamba2,
    train_fully_encrypted_toy_mamba2,
    train_plaintext_toy_mamba2,
)


def _simulated_training_config() -> FHEConfig:
    return FHEConfig(mode=2, force_simulation=True, simulate_when_openfhe_missing=True)


def test_toy_mamba2_training_updates_parameters():
    initial = default_toy_mamba2_parameters()
    result = train_plaintext_toy_mamba2(ToyMamba2TrainConfig(steps=2, lr=0.05))

    assert any(
        abs(result.final_params[name] - initial[name]) > 1e-12
        for name in initial
    )
    assert len(result.losses) == 2


def test_toy_mamba2_client_assisted_matches_plaintext_simulated():
    cfg = ToyMamba2TrainConfig(steps=3, lr=0.05)
    plaintext = train_plaintext_toy_mamba2(cfg)
    encrypted = train_client_assisted_fhe_toy_mamba2(
        cfg,
        fhe_config=_simulated_training_config(),
    )

    assert encrypted.losses == pytest.approx(plaintext.losses, abs=1e-10)
    for name, value in plaintext.final_params.items():
        assert encrypted.final_params[name] == pytest.approx(value, abs=1e-10)


def test_toy_mamba2_fully_encrypted_matches_plaintext_simulated():
    cfg = ToyMamba2TrainConfig(steps=3, lr=0.05)
    plaintext = train_plaintext_toy_mamba2(cfg)
    encrypted = train_fully_encrypted_toy_mamba2(
        cfg,
        fhe_config=_simulated_training_config(),
    )

    assert encrypted.losses == pytest.approx(plaintext.losses, abs=1e-10)
    for name, value in plaintext.final_params.items():
        assert encrypted.final_params[name] == pytest.approx(value, abs=1e-10)


def test_toy_mamba2_training_comparison_passes():
    comparison = compare_toy_mamba2_training(
        ToyMamba2TrainConfig(steps=3, lr=0.05),
        fhe_config=_simulated_training_config(),
        atol=1e-10,
    )

    assert comparison.passed
    assert comparison.max_client_param_abs_error <= 1e-10
    assert comparison.max_fully_param_abs_error <= 1e-10
    assert comparison.max_client_loss_abs_error <= 1e-10
    assert comparison.max_fully_loss_abs_error <= 1e-10


def test_toy_mamba2_compare_cli_simulated(tmp_path):
    report_path = tmp_path / "toy_train_compare.json"
    completed = subprocess.run(
        [
            sys.executable,
            "tools/fhe_toy_mamba2_train_compare.py",
            "--simulate",
            "--steps",
            "3",
            "--lr",
            "0.05",
            "--atol",
            "1e-10",
            "--report-json",
            str(report_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    stdout_report = json.loads(completed.stdout)
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert stdout_report["passed"]
    assert saved_report["passed"]
    assert saved_report["ckks"]["simulated"]
