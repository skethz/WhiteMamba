import json
import os
import pytest
import subprocess
import sys
import torch

from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.plaintext_reference import FHEMamba1
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
from mamba_ssm.fhe.validation import (
    estimate_packed_fhe_cost,
    make_hidden_validation_sample,
    results_passed,
    validate_mamba1_encrypted_forward,
    validate_model_mamba1_mixers,
    validate_packed_encrypted_logits,
)
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def _tiny_model():
    cfg = make_fhe_mamba_config(
        MambaConfig(
            d_model=1,
            n_layer=1,
            vocab_size=8,
            ssm_cfg={
                "layer": "Mamba1",
                "d_state": 1,
                "d_conv": 1,
                "expand": 1,
                "dt_rank": 1,
            },
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=8,
        )
    )
    model = MambaLMHeadModel(cfg).double()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.05, 0.05)
        mixer = model.backbone.layers[0].mixer
        mixer.A_log.zero_()
        mixer.D.fill_(0.25)
        mixer.dt_proj.bias.zero_()
    return model


def _tiny_packed_model():
    cfg = make_fhe_mamba_config(
        MambaConfig(
            d_model=2,
            n_layer=1,
            vocab_size=8,
            ssm_cfg={
                "layer": "Mamba2",
                "d_state": 1,
                "d_conv": 2,
                "expand": 1,
                "headdim": 1,
                "d_ssm": 1,
                "ngroups": 1,
                "rmsnorm": True,
            },
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=8,
        )
    )
    model = MambaLMHeadModel(cfg).double()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.05, 0.05)
        model.backbone.norm_f.weight.fill_(1.0)
        model.backbone.norm_f.bias.zero_()
        model.backbone.layers[0].norm.weight.fill_(1.0)
        model.backbone.layers[0].norm.bias.zero_()
    return model


def _tiny_weightless_model():
    cfg = make_fhe_mamba_config(
        MambaConfig(
            d_model=2,
            n_layer=1,
            vocab_size=8,
            ssm_cfg={
                "layer": "WeightlessMamba",
                "d_state": 3,
                "d_conv": 2,
            },
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=8,
        )
    )
    model = MambaLMHeadModel(cfg).double()
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.05, 0.05)
        model.backbone.norm_f.weight.fill_(1.0)
        model.backbone.norm_f.bias.zero_()
        model.backbone.layers[0].norm.weight.fill_(1.0)
        model.backbone.layers[0].norm.bias.zero_()
    return model


def test_validate_mamba1_encrypted_forward_passes():
    fhe_cfg = FHEConfig(enabled=True, simulate_when_openfhe_missing=True)
    backend = OpenFHECKKSBackend(fhe_cfg)
    module = FHEMamba1(
        d_model=1,
        d_state=1,
        d_conv=1,
        expand=1,
        dt_rank=1,
        fhe_cfg=fhe_cfg,
    ).double()
    sample = torch.tensor([[[0.05]]], dtype=torch.float64)

    result = validate_mamba1_encrypted_forward(module, sample, backend, atol=1e-8, rtol=1e-8)

    assert result.passed
    assert isinstance(result.simulated, bool)
    assert result.max_abs_error <= 1e-8


def test_validate_model_mamba1_mixers_simulated_passes():
    model = _tiny_model()

    results = validate_model_mamba1_mixers(
        model,
        fhe_cfg={"enabled": True, "simulate_when_openfhe_missing": True},
        seq_len=1,
        sample_scale=0.05,
        max_d_model=1,
        atol=1e-8,
        rtol=1e-8,
    )

    assert len(results) == 1
    assert results_passed(results)


def test_validate_model_mamba1_mixers_respects_size_guard():
    model = _tiny_model()

    with pytest.raises(ValueError, match="above max_d_model"):
        validate_model_mamba1_mixers(
            model,
            fhe_cfg={"enabled": True, "simulate_when_openfhe_missing": True},
            max_d_model=0,
        )


def test_make_hidden_validation_sample_is_seeded():
    first = make_hidden_validation_sample(d_model=2, seq_len=2, seed=123)
    second = make_hidden_validation_sample(d_model=2, seq_len=2, seed=123)

    assert torch.equal(first, second)


def test_validate_packed_encrypted_logits_simulated_passes():
    model = _tiny_packed_model()
    backend = OpenFHECKKSBackend(
        FHEConfig(enabled=True, simulate_when_openfhe_missing=True, force_simulation=True, slot_count=8)
    )

    result = validate_packed_encrypted_logits(
        model,
        torch.tensor([[1, 2]], dtype=torch.long),
        backend,
        max_output_features=4,
        atol=1e-8,
        rtol=1e-8,
    )

    assert result.passed
    assert result.privacy_boundary == "hidden_embeddings"
    assert result.encrypted_shape == (1, 4)
    assert result.top_indices


def test_estimate_packed_fhe_cost_counts_mamba2_state_terms():
    model = _tiny_packed_model()

    estimate = estimate_packed_fhe_cost(
        model,
        torch.tensor([[1, 2]], dtype=torch.long),
        max_output_features=4,
    )

    assert estimate.seq_len == 2
    assert estimate.num_last_tokens == 1
    assert estimate.layer_count == 1
    assert estimate.d_model == 2
    assert estimate.output_features == 4
    assert estimate.recurrence_state_terms == 2
    assert estimate.conv_channel_terms == 12
    assert estimate.lm_head_dot_products == 4
    assert estimate.mixer_input_dot_products == 2 * model.backbone.layers[0].mixer.in_proj.weight.shape[0]


def test_estimate_packed_fhe_cost_counts_weightless_terms():
    model = _tiny_weightless_model()

    estimate = estimate_packed_fhe_cost(
        model,
        torch.tensor([[1, 2]], dtype=torch.long),
        max_output_features=4,
    )

    assert estimate.seq_len == 2
    assert estimate.layer_count == 1
    assert estimate.d_model == 2
    assert estimate.output_features == 4
    assert estimate.mixer_input_dot_products == 0
    assert estimate.recurrence_state_terms == 12
    assert estimate.conv_channel_terms == 8


def test_validate_packed_encrypted_logits_rejects_batch_size_above_one():
    model = _tiny_packed_model()
    backend = OpenFHECKKSBackend(
        FHEConfig(enabled=True, simulate_when_openfhe_missing=True, force_simulation=True, slot_count=8)
    )

    with pytest.raises(ValueError, match="batch size 1"):
        validate_packed_encrypted_logits(model, torch.tensor([[1], [2]], dtype=torch.long), backend)


def test_fhe_run_packed_logits_cli_simulated(tmp_path):
    model = _tiny_packed_model()
    checkpoint = tmp_path / "checkpoint"
    report = tmp_path / "report.json"
    model.save_pretrained(checkpoint)
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["PYTHONNOUSERSITE"] = "1"

    result = subprocess.run(
        [
            sys.executable,
            "tools/fhe_run_packed_logits.py",
            str(checkpoint),
            "--input-ids",
            "1,2",
            "--simulate",
            "--max-output-features",
            "4",
            "--max-vocab-output",
            "4",
            "--report-json",
            str(report),
        ],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["passed"]
    assert payload["input_source"]["kind"] == "input_ids"
    assert payload["result"]["encrypted_shape"] == [1, 4]
    assert payload["limits"]["privacy_boundary"] == "hidden_embeddings"
    assert payload["cost_estimate"]["recurrence_state_terms"] == 2


def test_fhe_run_packed_logits_cli_cost_only_reports_estimate(tmp_path):
    model = _tiny_packed_model()
    checkpoint = tmp_path / "checkpoint"
    report = tmp_path / "report.json"
    model.save_pretrained(checkpoint)
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["PYTHONNOUSERSITE"] = "1"

    result = subprocess.run(
        [
            sys.executable,
            "tools/fhe_run_packed_logits.py",
            str(checkpoint),
            "--input-ids",
            "1,2",
            "--simulate",
            "--max-output-features",
            "4",
            "--cost-only",
            "--report-json",
            str(report),
        ],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["passed"] is None
    assert payload["result"] is None
    assert payload["cost_estimate"]["recurrence_state_terms"] == 2
    assert payload["cost_estimate"]["lm_head_dot_products"] == 4


def test_fhe_run_packed_logits_cli_rejects_high_state_cost(tmp_path):
    model = _tiny_packed_model()
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["PYTHONNOUSERSITE"] = "1"

    result = subprocess.run(
        [
            sys.executable,
            "tools/fhe_run_packed_logits.py",
            str(checkpoint),
            "--input-ids",
            "1,2",
            "--simulate",
            "--max-output-features",
            "4",
            "--max-state-terms",
            "1",
        ],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "recurrence_state_terms=2" in result.stderr


def test_fhe_run_packed_logits_cli_supports_weightless_checkpoint(tmp_path):
    model = _tiny_weightless_model()
    checkpoint = tmp_path / "checkpoint"
    report = tmp_path / "report.json"
    model.save_pretrained(checkpoint)
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["PYTHONNOUSERSITE"] = "1"

    result = subprocess.run(
        [
            sys.executable,
            "tools/fhe_run_packed_logits.py",
            str(checkpoint),
            "--input-ids",
            "1",
            "--simulate",
            "--max-output-features",
            "4",
            "--max-vocab-output",
            "4",
            "--report-json",
            str(report),
        ],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["passed"]
    assert payload["cost_estimate"]["mixer_input_dot_products"] == 0
    assert payload["cost_estimate"]["recurrence_state_terms"] == 6
    assert payload["limits"]["packed_blocks"] == ["FHEMamba2", "FHEMamba3", "FHEWeightlessMamba"]


def test_fhe_weightless_demo_cli_simulated(tmp_path):
    report = tmp_path / "weightless_report.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["PYTHONNOUSERSITE"] = "1"

    result = subprocess.run(
        [
            sys.executable,
            "tools/fhe_weightless_demo.py",
            "--simulate",
            "--input-ids",
            "1",
            "--d-model",
            "1",
            "--d-state",
            "1",
            "--d-conv",
            "1",
            "--vocab-size",
            "4",
            "--max-output-features",
            "4",
            "--report-json",
            str(report),
        ],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["passed"]
    assert payload["weightless_mixer"]["type"] == "FHEWeightlessMamba"
    assert payload["weightless_mixer"]["trainable_parameters"] == 0
    assert payload["cost_estimate"]["recurrence_state_terms"] == 1
    assert payload["ckks"]["simulated"]


def test_fhe_run_packed_logits_cli_requires_one_input_source(tmp_path):
    model = _tiny_packed_model()
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["PYTHONNOUSERSITE"] = "1"

    result = subprocess.run(
        [
            sys.executable,
            "tools/fhe_run_packed_logits.py",
            str(checkpoint),
            "--simulate",
            "--max-output-features",
            "4",
        ],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "one of the arguments --input-ids --prompt is required" in result.stderr
