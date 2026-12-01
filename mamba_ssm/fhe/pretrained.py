from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import torch
from torch import nn

from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.plaintext_reference import FHEMamba2
from mamba_ssm.models.config_mamba import MambaConfig


@dataclass(frozen=True)
class TensorInfo:
    key: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class LoadedTensor:
    target_key: str
    source_key: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class ShapeMismatch:
    target_key: str
    source_key: str
    target_shape: tuple[int, ...]
    source_shape: tuple[int, ...]


@dataclass
class PretrainedImportReport:
    loaded: list[LoadedTensor]
    missing_targets: list[TensorInfo]
    unexpected_sources: list[TensorInfo]
    shape_mismatches: list[ShapeMismatch]

    @property
    def loaded_count(self) -> int:
        return len(self.loaded)

    @property
    def missing_count(self) -> int:
        return len(self.missing_targets)

    @property
    def unexpected_count(self) -> int:
        return len(self.unexpected_sources)

    @property
    def mismatch_count(self) -> int:
        return len(self.shape_mismatches)

    def to_dict(self) -> dict[str, Any]:
        return {
            "loaded": [asdict(item) for item in self.loaded],
            "missing_targets": [asdict(item) for item in self.missing_targets],
            "unexpected_sources": [asdict(item) for item in self.unexpected_sources],
            "shape_mismatches": [asdict(item) for item in self.shape_mismatches],
            "summary": {
                "loaded": self.loaded_count,
                "missing_targets": self.missing_count,
                "unexpected_sources": self.unexpected_count,
                "shape_mismatches": self.mismatch_count,
            },
        }

    def format_summary(self, max_items: int = 8) -> str:
        lines = [
            "FHE pretrained import report:",
            f"  loaded: {self.loaded_count}",
            f"  missing target tensors: {self.missing_count}",
            f"  unexpected source tensors: {self.unexpected_count}",
            f"  shape mismatches: {self.mismatch_count}",
        ]
        if self.shape_mismatches:
            lines.append("  mismatches:")
            for item in self.shape_mismatches[:max_items]:
                lines.append(
                    f"    {item.source_key} {item.source_shape} -> "
                    f"{item.target_key} {item.target_shape}"
                )
        if self.missing_targets:
            lines.append("  missing targets:")
            for item in self.missing_targets[:max_items]:
                lines.append(f"    {item.key} {item.shape}")
        if self.unexpected_sources:
            lines.append("  unexpected sources:")
            for item in self.unexpected_sources[:max_items]:
                lines.append(f"    {item.key} {item.shape}")
        return "\n".join(lines)


def _tensor_info(key: str, tensor: torch.Tensor) -> TensorInfo:
    return TensorInfo(key=key, shape=tuple(tensor.shape), dtype=str(tensor.dtype))


def _state_dict(source: nn.Module | Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    if isinstance(source, nn.Module):
        return source.state_dict()
    return source


def _config_dict(config: MambaConfig | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(config, MambaConfig):
        return dict(config.__dict__)
    valid_keys = {field.name for field in fields(MambaConfig)}
    return {key: value for key, value in dict(config).items() if key in valid_keys}


def make_fhe_mamba_config(
    config: MambaConfig | Mapping[str, Any],
    *,
    fhe_cfg: FHEConfig | Mapping[str, Any] | bool | None = None,
    fhe_mode: int | None = None,
    ssm_cfg_overrides: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> MambaConfig:
    """Return a MambaConfig that keeps pretrained architecture fields and applies an FHE mode."""

    data = _config_dict(config)
    if fhe_mode is not None:
        cfg = FHEConfig(mode=fhe_mode)
    else:
        cfg = FHEConfig.from_any({"enabled": True} if fhe_cfg is None else fhe_cfg)
    data["fhe_cfg"] = cfg.to_dict()
    if cfg.enabled:
        data["fused_add_norm"] = False
    if ssm_cfg_overrides:
        ssm_cfg = dict(data.get("ssm_cfg") or {})
        ssm_cfg.update(ssm_cfg_overrides)
        data["ssm_cfg"] = ssm_cfg
    data.update(overrides)
    return MambaConfig(**data)


def _candidate_source_keys(target_key: str) -> tuple[str, ...]:
    candidates = [target_key]
    if target_key == "norm_weight" or target_key.endswith(".norm_weight"):
        candidates.append(target_key[: -len("norm_weight")] + "norm.weight")
    if target_key.startswith("module."):
        candidates.append(target_key[len("module.") :])
    else:
        candidates.append(f"module.{target_key}")
    return tuple(dict.fromkeys(candidates))


def copy_compatible_pretrained_weights(
    target: nn.Module,
    source: nn.Module | Mapping[str, torch.Tensor],
) -> PretrainedImportReport:
    """Copy shape-compatible pretrained tensors into an FHE model.

    This intentionally performs a partial import. Official Mamba checkpoints
    contain operations that FHEMamba approximates, so unsupported or reshaped
    tensors are left at the FHE model initialization and reported.
    """

    source_state = _state_dict(source)
    target_state = target.state_dict()
    used_sources: set[str] = set()
    loaded: list[LoadedTensor] = []
    missing_targets: list[TensorInfo] = []
    shape_mismatches: list[ShapeMismatch] = []

    with torch.no_grad():
        for target_key, target_tensor in target_state.items():
            candidate_keys = _candidate_source_keys(target_key)
            found_key = next((key for key in candidate_keys if key in source_state), None)
            if found_key is None:
                missing_targets.append(_tensor_info(target_key, target_tensor))
                continue

            source_tensor = source_state[found_key]
            used_sources.add(found_key)
            if tuple(source_tensor.shape) != tuple(target_tensor.shape):
                shape_mismatches.append(
                    ShapeMismatch(
                        target_key=target_key,
                        source_key=found_key,
                        target_shape=tuple(target_tensor.shape),
                        source_shape=tuple(source_tensor.shape),
                    )
                )
                continue

            target_tensor.copy_(source_tensor.to(device=target_tensor.device, dtype=target_tensor.dtype))
            loaded.append(
                LoadedTensor(
                    target_key=target_key,
                    source_key=found_key,
                    shape=tuple(target_tensor.shape),
                    dtype=str(target_tensor.dtype),
                )
            )

    unexpected_sources = [
        _tensor_info(key, tensor)
        for key, tensor in source_state.items()
        if key not in used_sources
    ]
    return PretrainedImportReport(
        loaded=loaded,
        missing_targets=missing_targets,
        unexpected_sources=unexpected_sources,
        shape_mismatches=shape_mismatches,
    )


def make_sliced_fhe_mamba2_config(
    config: MambaConfig | Mapping[str, Any],
    *,
    d_model: int = 1,
    n_layer: int = 1,
    vocab_size: int = 4,
    d_state: int = 1,
    d_conv: int = 1,
    expand: int = 1,
    headdim: int = 1,
    d_ssm: int | None = None,
    ngroups: int = 1,
    fhe_cfg: FHEConfig | Mapping[str, Any] | bool | None = None,
    fhe_mode: int | None = None,
) -> MambaConfig:
    data = _config_dict(config)
    d_ssm = expand * d_model if d_ssm is None else d_ssm
    return make_fhe_mamba_config(
        data,
        fhe_cfg=fhe_cfg,
        fhe_mode=fhe_mode,
        d_model=d_model,
        n_layer=n_layer,
        vocab_size=vocab_size,
        d_intermediate=0,
        ssm_cfg_overrides={
            "layer": "Mamba2",
            "d_state": d_state,
            "d_conv": d_conv,
            "expand": expand,
            "headdim": headdim,
            "d_ssm": d_ssm,
            "ngroups": ngroups,
            "rmsnorm": True,
        },
        fused_add_norm=False,
        pad_vocab_size_multiple=1,
    )


def _mamba2_layout(module: FHEMamba2) -> dict[str, int]:
    d_in_proj = module.in_proj.weight.shape[0]
    d_mlp = (d_in_proj - 2 * module.d_ssm - 2 * module.ngroups * module.d_state - module.nheads) // 2
    z0 = 0
    x0 = z0 + d_mlp
    z = x0 + d_mlp
    xbc = z + module.d_ssm
    conv_dim = module.d_ssm + 2 * module.ngroups * module.d_state
    dt = xbc + conv_dim
    return {
        "d_mlp": d_mlp,
        "z0": z0,
        "x0": x0,
        "z": z,
        "xbc": xbc,
        "conv_dim": conv_dim,
        "dt": dt,
    }


def _copy_prefix(target: torch.Tensor, source: torch.Tensor, *, rows: int | None = None, cols: int | None = None) -> None:
    slices_t = []
    slices_s = []
    if target.ndim == 0:
        target.copy_(source)
        return
    for dim, (target_size, source_size) in enumerate(zip(target.shape, source.shape)):
        limit = min(target_size, source_size)
        if dim == 0 and rows is not None:
            limit = min(limit, rows)
        if dim == 1 and cols is not None:
            limit = min(limit, cols)
        slices_t.append(slice(0, limit))
        slices_s.append(slice(0, limit))
    target[tuple(slices_t)].copy_(source[tuple(slices_s)].to(device=target.device, dtype=target.dtype))


def _copy_linear_segment(
    target: torch.Tensor,
    target_offset: int,
    source: torch.Tensor,
    source_offset: int,
    *,
    rows: int,
    cols: int,
) -> None:
    rows = min(rows, target.shape[0] - target_offset, source.shape[0] - source_offset)
    cols = min(cols, target.shape[1], source.shape[1])
    if rows <= 0 or cols <= 0:
        return
    target[target_offset : target_offset + rows, :cols].copy_(
        source[source_offset : source_offset + rows, :cols].to(device=target.device, dtype=target.dtype)
    )


def _copy_mamba2_mixer_slice(target: FHEMamba2, source: FHEMamba2) -> list[str]:
    loaded = []
    target_layout = _mamba2_layout(target)
    source_layout = _mamba2_layout(source)
    cols = min(target.d_model, source.d_model)

    _copy_linear_segment(
        target.in_proj.weight,
        target_layout["z"],
        source.in_proj.weight,
        source_layout["z"],
        rows=min(target.d_ssm, source.d_ssm),
        cols=cols,
    )
    loaded.append("in_proj.weight.z")
    _copy_linear_segment(
        target.in_proj.weight,
        target_layout["xbc"],
        source.in_proj.weight,
        source_layout["xbc"],
        rows=min(target_layout["conv_dim"], source_layout["conv_dim"]),
        cols=cols,
    )
    loaded.append("in_proj.weight.xBC")
    _copy_linear_segment(
        target.in_proj.weight,
        target_layout["dt"],
        source.in_proj.weight,
        source_layout["dt"],
        rows=min(target.nheads, source.nheads),
        cols=cols,
    )
    loaded.append("in_proj.weight.dt")
    if target.in_proj.bias is not None and source.in_proj.bias is not None:
        for name in ("z", "xbc", "dt"):
            rows = {
                "z": min(target.d_ssm, source.d_ssm),
                "xbc": min(target_layout["conv_dim"], source_layout["conv_dim"]),
                "dt": min(target.nheads, source.nheads),
            }[name]
            target_offset = target_layout[name]
            source_offset = source_layout[name]
            target.in_proj.bias[target_offset : target_offset + rows].copy_(
                source.in_proj.bias[source_offset : source_offset + rows].to(
                    device=target.in_proj.bias.device,
                    dtype=target.in_proj.bias.dtype,
                )
            )
        loaded.append("in_proj.bias")

    conv_channels = min(target_layout["conv_dim"], source_layout["conv_dim"])
    kernel = min(target.d_conv, source.d_conv)
    target.conv1d.weight[:conv_channels, :, -kernel:].copy_(
        source.conv1d.weight[:conv_channels, :, -kernel:].to(
            device=target.conv1d.weight.device,
            dtype=target.conv1d.weight.dtype,
        )
    )
    loaded.append("conv1d.weight")
    if target.conv1d.bias is not None and source.conv1d.bias is not None:
        _copy_prefix(target.conv1d.bias, source.conv1d.bias, rows=conv_channels)
        loaded.append("conv1d.bias")

    _copy_prefix(target.dt_bias, source.dt_bias, rows=target.nheads)
    _copy_prefix(target.A_log, source.A_log, rows=target.nheads)
    _copy_prefix(target.D, source.D, rows=target.D.numel())
    _copy_prefix(target.norm_weight, source.norm_weight, rows=target.norm_weight.numel())
    _copy_prefix(target.out_proj.weight, source.out_proj.weight, rows=target.d_model, cols=target.d_inner)
    if target.out_proj.bias is not None and source.out_proj.bias is not None:
        _copy_prefix(target.out_proj.bias, source.out_proj.bias, rows=target.d_model)
    loaded.extend(["dt_bias", "A_log", "D", "norm_weight", "out_proj"])
    return loaded


def copy_sliced_fhe_mamba2_weights(target: nn.Module, source: nn.Module) -> dict[str, Any]:
    """Copy prefix slices from a full FHEMamba2 checkpoint into a tiny demo model.

    This is for runtime and FHE plumbing demos, not for preserving pretrained
    quality. It keeps Mamba2 segment boundaries aligned before slicing.
    """

    loaded: list[str] = []
    with torch.no_grad():
        _copy_prefix(target.backbone.embedding.weight, source.backbone.embedding.weight)
        loaded.append("backbone.embedding.weight")
        layer_count = min(len(target.backbone.layers), len(source.backbone.layers))
        for layer_idx in range(layer_count):
            target_layer = target.backbone.layers[layer_idx]
            source_layer = source.backbone.layers[layer_idx]
            _copy_prefix(target_layer.norm.weight, source_layer.norm.weight)
            if getattr(target_layer.norm, "bias", None) is not None and getattr(source_layer.norm, "bias", None) is not None:
                _copy_prefix(target_layer.norm.bias, source_layer.norm.bias)
            loaded.append(f"backbone.layers.{layer_idx}.norm")
            if not isinstance(target_layer.mixer, FHEMamba2) or not isinstance(source_layer.mixer, FHEMamba2):
                raise ValueError("copy_sliced_fhe_mamba2_weights requires FHEMamba2 source and target mixers")
            for name in _copy_mamba2_mixer_slice(target_layer.mixer, source_layer.mixer):
                loaded.append(f"backbone.layers.{layer_idx}.mixer.{name}")
        _copy_prefix(target.backbone.norm_f.weight, source.backbone.norm_f.weight)
        if getattr(target.backbone.norm_f, "bias", None) is not None and getattr(source.backbone.norm_f, "bias", None) is not None:
            _copy_prefix(target.backbone.norm_f.bias, source.backbone.norm_f.bias)
        loaded.append("backbone.norm_f")
        _copy_prefix(target.lm_head.weight, source.lm_head.weight)
        if getattr(target.lm_head, "bias", None) is not None and getattr(source.lm_head, "bias", None) is not None:
            _copy_prefix(target.lm_head.bias, source.lm_head.bias)
        loaded.append("lm_head.weight")
    return {
        "loaded": loaded,
        "summary": {
            "loaded_segments": len(loaded),
            "source_layers": len(source.backbone.layers),
            "target_layers": len(target.backbone.layers),
            "source_d_model": int(source.config.d_model),
            "target_d_model": int(target.config.d_model),
            "source_vocab_size": int(source.backbone.embedding.num_embeddings),
            "target_vocab_size": int(target.backbone.embedding.num_embeddings),
        },
    }


def load_fhe_mamba_from_pretrained(
    pretrained_model_name: str,
    *,
    fhe_cfg: FHEConfig | Mapping[str, Any] | bool | None = None,
    fhe_mode: int | None = None,
    ssm_cfg_overrides: Mapping[str, Any] | None = None,
    device=None,
    dtype=None,
    **config_overrides: Any,
):
    """Load an official checkpoint into an FHE-compatible MambaLMHeadModel.

    Returns ``(model, report)``. The model is ready for plaintext fine-tuning or
    FHE inference checks, but the imported checkpoint is not expected to be a
    behaviorally exact encrypted drop-in without calibration or fine-tuning.
    """

    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    from mamba_ssm.utils.hf import load_config_hf, load_state_dict_hf

    base_config = load_config_hf(pretrained_model_name)
    config = make_fhe_mamba_config(
        base_config,
        fhe_cfg=fhe_cfg,
        fhe_mode=fhe_mode,
        ssm_cfg_overrides=ssm_cfg_overrides,
        **config_overrides,
    )
    model = MambaLMHeadModel(config, device=device, dtype=dtype)
    source_state = load_state_dict_hf(pretrained_model_name, device=device, dtype=dtype)
    report = copy_compatible_pretrained_weights(model, source_state)
    model.pretrained_import_report = report
    return model, report
