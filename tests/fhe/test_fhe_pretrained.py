import torch

from mamba_ssm.fhe import FHEConfig, FHEMamba2
from mamba_ssm.fhe.pretrained import (
    copy_compatible_pretrained_weights,
    copy_sliced_fhe_mamba2_weights,
    make_fhe_mamba_config,
    make_sliced_fhe_mamba2_config,
)
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def test_make_fhe_mamba_config_enables_fhe_and_disables_fused_norm():
    base = {
        "d_model": 4,
        "n_layer": 1,
        "vocab_size": 16,
        "ssm_cfg": {"layer": "Mamba1", "d_state": 2},
        "rms_norm": True,
        "fused_add_norm": True,
    }

    config = make_fhe_mamba_config(base, ssm_cfg_overrides={"d_conv": 2, "expand": 1})

    assert FHEConfig.from_any(config.fhe_cfg).enabled
    assert config.fused_add_norm is False
    assert config.ssm_cfg["layer"] == "Mamba1"
    assert config.ssm_cfg["d_state"] == 2
    assert config.ssm_cfg["d_conv"] == 2
    assert config.ssm_cfg["expand"] == 1


def test_copy_pretrained_weights_loads_matching_fhe_mamba1_tensors():
    torch.manual_seed(0)
    config = make_fhe_mamba_config(
        MambaConfig(
            d_model=4,
            n_layer=1,
            vocab_size=16,
            ssm_cfg={
                "layer": "Mamba1",
                "d_state": 2,
                "d_conv": 2,
                "expand": 1,
                "dt_rank": 1,
            },
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=8,
        )
    )
    model = MambaLMHeadModel(config)
    target_state = model.state_dict()
    source_state = {}
    loaded_keys = [
        "backbone.embedding.weight",
        "backbone.layers.0.mixer.in_proj.weight",
        "backbone.layers.0.mixer.conv1d.weight",
        "backbone.layers.0.mixer.x_proj.weight",
        "backbone.layers.0.mixer.dt_proj.weight",
        "backbone.layers.0.mixer.A_log",
        "backbone.layers.0.mixer.D",
        "backbone.layers.0.mixer.out_proj.weight",
        "backbone.layers.0.norm.weight",
        "backbone.norm_f.weight",
        "lm_head.weight",
    ]
    for index, key in enumerate(loaded_keys, start=1):
        source_state[key] = torch.full_like(target_state[key], index / 10)
    source_state["lm_head.weight"] = source_state["backbone.embedding.weight"].clone()

    report = copy_compatible_pretrained_weights(model, source_state)
    updated_state = model.state_dict()

    assert report.loaded_count == len(loaded_keys)
    assert report.mismatch_count == 0
    for key in loaded_keys:
        assert torch.allclose(updated_state[key], source_state[key])
    assert "backbone.layers.0.norm.bias" in {item.key for item in report.missing_targets}


def test_copy_pretrained_weights_remaps_official_gated_norm_key():
    module = FHEMamba2(
        d_model=4,
        d_state=2,
        d_conv=2,
        expand=2,
        headdim=2,
        ngroups=1,
        rmsnorm=True,
        fhe_cfg={"enabled": True},
    )
    source_state = {"norm.weight": torch.full_like(module.norm_weight, 0.75)}

    report = copy_compatible_pretrained_weights(module, source_state)

    assert torch.allclose(module.norm_weight, torch.full_like(module.norm_weight, 0.75))
    assert report.loaded_count == 1
    assert report.loaded[0].source_key == "norm.weight"
    assert report.loaded[0].target_key == "norm_weight"


def test_copy_pretrained_weights_reports_shape_mismatch():
    module = FHEMamba2(
        d_model=4,
        d_state=2,
        d_conv=2,
        expand=2,
        headdim=2,
        ngroups=1,
        rmsnorm=False,
        fhe_cfg={"enabled": True},
    )
    source_state = {"D": torch.ones(module.D.numel() + 1)}

    report = copy_compatible_pretrained_weights(module, source_state)

    assert report.loaded_count == 0
    assert report.mismatch_count == 1
    assert report.shape_mismatches[0].target_key == "D"
    assert report.shape_mismatches[0].source_key == "D"


def test_copy_sliced_fhe_mamba2_weights_produces_finite_tiny_model():
    torch.manual_seed(42)
    source_cfg = make_fhe_mamba_config(
        MambaConfig(
            d_model=4,
            n_layer=2,
            vocab_size=12,
            ssm_cfg={
                "layer": "Mamba2",
                "d_state": 2,
                "d_conv": 2,
                "expand": 1,
                "headdim": 1,
                "d_ssm": 4,
                "ngroups": 1,
                "rmsnorm": True,
            },
            rms_norm=True,
            fused_add_norm=True,
            pad_vocab_size_multiple=1,
        )
    )
    target_cfg = make_sliced_fhe_mamba2_config(
        source_cfg,
        d_model=1,
        n_layer=1,
        vocab_size=4,
        d_state=1,
        d_conv=1,
        expand=1,
        headdim=1,
    )
    source = MambaLMHeadModel(source_cfg).double()
    target = MambaLMHeadModel(target_cfg).double()
    with torch.no_grad():
        for param in source.parameters():
            param.uniform_(-0.05, 0.05)

    report = copy_sliced_fhe_mamba2_weights(target, source)
    logits = target(torch.tensor([[1]], dtype=torch.long)).logits

    assert report["summary"]["source_d_model"] == 4
    assert report["summary"]["target_d_model"] == 1
    assert report["summary"]["loaded_segments"] > 0
    assert logits.shape == (1, 1, 4)
    assert torch.isfinite(logits).all()
