# Copyright (c) 2023, Albert Gu, Tri Dao.

import math
from functools import partial
import json
import os
import copy

from collections import namedtuple

import torch
import torch.nn as nn

from mamba_ssm.models.config_mamba import MambaConfig
try:
    from mamba_ssm.modules.mamba_simple import Mamba
except Exception:
    Mamba = None
try:
    from mamba_ssm.modules.mamba2 import Mamba2
except Exception:
    Mamba2 = None
try:
    from mamba_ssm.modules.mamba3 import Mamba3
except Exception:
    Mamba3 = None
from mamba_ssm.modules.mha import MHA
from mamba_ssm.modules.mlp import GatedMLP
from mamba_ssm.modules.block import Block
from mamba_ssm.utils.generation import GenerationMixin
from mamba_ssm.utils.hf import load_config_hf, load_state_dict_hf
from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.plaintext_reference import FHEMamba1, FHEMamba2, FHEMamba3, FHEWeightlessMamba
from mamba_ssm.fhe.poly_ops import FHEAffineNorm
from mamba_ssm.fhe.ckks_backend import EncryptedTensor, OpenFHECKKSBackend
from mamba_ssm.fhe.encrypted_ops import (
    encrypted_add_tensors,
    encrypted_affine_norm,
    encrypted_last_tokens,
    encrypted_linear_last_dim,
)
from mamba_ssm.fhe.lm_training import (
    EncryptedLMHeadState,
    FHELMHeadTrainConfig,
    train_client_assisted_lm_head_step,
    train_fully_encrypted_lm_head_step,
)
from mamba_ssm.fhe.packed_ops import (
    PackedEncryptedTensor,
    encrypt_packed_tensor,
    packed_add,
    packed_affine_last_dim,
    packed_last_tokens,
    packed_linear_to_packed,
    packed_reshape,
    packed_rowwise_linear_to_packed,
)

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


def create_block(
    d_model,
    d_intermediate,
    ssm_cfg=None,
    fhe_cfg=None,
    attn_layer_idx=None,
    attn_cfg=None,
    norm_epsilon=1e-5,
    rms_norm=False,
    residual_in_fp32=False,
    fused_add_norm=False,
    layer_idx=None,
    device=None,
    dtype=None,
):
    if ssm_cfg is None:
        ssm_cfg = {}
    fhe_cfg = FHEConfig.from_any(fhe_cfg)
    if attn_layer_idx is None:
        attn_layer_idx = []
    if attn_cfg is None:
        attn_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    if layer_idx not in attn_layer_idx:
        # Create a copy of the config to modify
        ssm_cfg = copy.deepcopy(ssm_cfg) if ssm_cfg is not None else {}
        ssm_layer = ssm_cfg.pop("layer", "Mamba1")
        if ssm_layer not in ["Mamba1", "Mamba2", "Mamba3", "WeightlessMamba"]:
            raise ValueError(
                f"Invalid ssm_layer: {ssm_layer}, only support Mamba1, Mamba2, Mamba3, and WeightlessMamba"
            )
        if fhe_cfg.enabled:
            fhe_cfg.require_supported()
            mixer_impl = {
                "Mamba1": FHEMamba1,
                "Mamba2": FHEMamba2,
                "Mamba3": FHEMamba3,
                "WeightlessMamba": FHEWeightlessMamba,
            }[ssm_layer]
            ssm_cfg["fhe_cfg"] = fhe_cfg
            if ssm_layer == "Mamba1":
                ssm_cfg["use_fast_path"] = False
            elif ssm_layer == "Mamba2":
                ssm_cfg["use_mem_eff_path"] = False
        else:
            mixer_impl = {
                "Mamba1": Mamba,
                "Mamba2": Mamba2,
                "Mamba3": Mamba3,
                "WeightlessMamba": FHEWeightlessMamba,
            }[ssm_layer]
            if mixer_impl is None:
                raise ImportError(f"{ssm_layer} is unavailable; compiled CUDA/Triton dependencies may be missing")
        mixer_cls = partial(
            mixer_impl,
            layer_idx=layer_idx,
            **ssm_cfg,
            **factory_kwargs
        )
    else:
        mixer_cls = partial(MHA, layer_idx=layer_idx, **attn_cfg, **factory_kwargs)
    if fhe_cfg.enabled:
        norm_cls = partial(FHEAffineNorm, eps=norm_epsilon, **factory_kwargs)
        fused_add_norm = False
    else:
        norm_cls = partial(
            nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
        )
    if d_intermediate == 0:
        mlp_cls = nn.Identity
    else:
        mlp_cls = partial(
            GatedMLP, hidden_features=d_intermediate, out_features=d_model, **factory_kwargs
        )
    block = Block(
        d_model,
        mixer_cls,
        mlp_cls,
        norm_cls=norm_cls,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block


# https://github.com/huggingface/transformers/blob/c28d04e9e252a1a099944e325685f14d242ecdcd/src/transformers/models/gpt2/modeling_gpt2.py#L454
def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,  # Now only used for embedding layer.
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


class MixerModel(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layer: int,
        d_intermediate: int,
        vocab_size: int,
        ssm_cfg=None,
        fhe_cfg=None,
        attn_layer_idx=None,
        attn_cfg=None,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = False,
        initializer_cfg=None,
        fused_add_norm=False,
        residual_in_fp32=False,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fhe_cfg = FHEConfig.from_any(fhe_cfg)
        if self.fhe_cfg.enabled:
            self.fhe_cfg.require_supported()
            fused_add_norm = False

        self.embedding = nn.Embedding(vocab_size, d_model, **factory_kwargs)

        # We change the order of residual and layer norm:
        # Instead of LN -> Attn / MLP -> Add, we do:
        # Add -> LN -> Attn / MLP / Mixer, returning both the residual branch (output of Add) and
        # the main branch (output of MLP / Mixer). The model definition is unchanged.
        # This is for performance reason: we can fuse add + layer_norm.
        self.fused_add_norm = fused_add_norm
        if self.fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

        self.layers = nn.ModuleList(
            [
                create_block(
                    d_model,
                    d_intermediate=d_intermediate,
                    ssm_cfg=ssm_cfg,
                    fhe_cfg=self.fhe_cfg,
                    attn_layer_idx=attn_layer_idx,
                    attn_cfg=attn_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    **factory_kwargs,
                )
                for i in range(n_layer)
            ]
        )

        norm_impl = FHEAffineNorm if self.fhe_cfg.enabled else (nn.LayerNorm if not rms_norm else RMSNorm)
        self.norm_f = norm_impl(d_model, eps=norm_epsilon, **factory_kwargs)

        self.apply(
            partial(
                _init_weights,
                n_layer=n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
                n_residuals_per_layer=1 if d_intermediate == 0 else 2,  # 2 if we have MLP
            )
        )

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }

    def forward(self, input_ids, inference_params=None, **mixer_kwargs):
        hidden_states = self.embedding(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states, residual, inference_params=inference_params, **mixer_kwargs
            )
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            # Set prenorm=False here since we don't need the residual
            hidden_states = layer_norm_fn(
                hidden_states,
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
                is_rms_norm=isinstance(self.norm_f, RMSNorm)
            )
        return hidden_states

    def forward_encrypted_hidden(
        self,
        hidden_states: EncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
    ) -> EncryptedTensor:
        self.fhe_cfg.require_inference_enabled()
        if isinstance(hidden_states, torch.Tensor):
            hidden_states = backend.encrypt_tensor_scalarwise(hidden_states)
        residual = None
        for layer in self.layers:
            if layer.fused_add_norm:
                raise NotImplementedError("Encrypted backbone does not support fused_add_norm")
            if layer.mlp is not None:
                raise NotImplementedError("Encrypted backbone currently requires d_intermediate=0")
            residual = (
                hidden_states
                if residual is None
                else encrypted_add_tensors(hidden_states, residual, backend)
            )
            normed = encrypted_affine_norm(residual, layer.norm, backend)
            if not hasattr(layer.mixer, "forward_encrypted"):
                raise NotImplementedError(
                    f"{type(layer.mixer).__name__} does not implement forward_encrypted"
                )
            hidden_states = layer.mixer.forward_encrypted(normed, backend)
        residual = hidden_states if residual is None else encrypted_add_tensors(hidden_states, residual, backend)
        return encrypted_affine_norm(residual, self.norm_f, backend)

    def forward_packed_encrypted_hidden(
        self,
        hidden_states: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
    ) -> PackedEncryptedTensor:
        self.fhe_cfg.require_inference_enabled()
        if isinstance(hidden_states, torch.Tensor):
            hidden_states = hidden_states.detach().cpu().double()
            if hidden_states.ndim == 3:
                if hidden_states.shape[0] != 1:
                    raise ValueError("Packed encrypted backbone currently supports batch size 1")
                hidden_states = hidden_states[0]
            if hidden_states.ndim != 2:
                raise ValueError(f"Expected hidden shape (seqlen, d_model), got {tuple(hidden_states.shape)}")
            hidden_states = encrypt_packed_tensor(hidden_states, backend)
        elif len(hidden_states.shape) == 3:
            if hidden_states.shape[0] != 1:
                raise ValueError("Packed encrypted backbone currently supports batch size 1")
            hidden_states = packed_reshape(hidden_states, (hidden_states.shape[1], hidden_states.shape[2]))
        if len(hidden_states.shape) != 2:
            raise ValueError(f"Expected packed hidden shape (seqlen, d_model), got {hidden_states.shape}")

        residual = None
        for layer in self.layers:
            if layer.fused_add_norm:
                raise NotImplementedError("Packed encrypted backbone does not support fused_add_norm")
            if layer.mlp is not None:
                raise NotImplementedError("Packed encrypted backbone currently requires d_intermediate=0")
            residual = hidden_states if residual is None else packed_add(hidden_states, residual, backend)
            normed = packed_affine_last_dim(
                residual,
                getattr(layer.norm, "weight", None),
                getattr(layer.norm, "bias", None),
                backend,
            )
            if not hasattr(layer.mixer, "forward_packed_encrypted"):
                raise NotImplementedError(
                    f"{type(layer.mixer).__name__} does not implement forward_packed_encrypted"
                )
            hidden_states = layer.mixer.forward_packed_encrypted(normed, backend)
        residual = hidden_states if residual is None else packed_add(hidden_states, residual, backend)
        return packed_affine_last_dim(
            residual,
            getattr(self.norm_f, "weight", None),
            getattr(self.norm_f, "bias", None),
            backend,
        )


class MambaLMHeadModel(nn.Module, GenerationMixin):

    def __init__(
        self,
        config: MambaConfig,
        initializer_cfg=None,
        device=None,
        dtype=None,
    ) -> None:
        self.config = config
        d_model = config.d_model
        n_layer = config.n_layer
        d_intermediate = config.d_intermediate
        vocab_size = config.vocab_size
        ssm_cfg = config.ssm_cfg
        fhe_cfg = FHEConfig.from_any(config.fhe_cfg)
        attn_layer_idx = config.attn_layer_idx
        attn_cfg = config.attn_cfg
        rms_norm = config.rms_norm
        residual_in_fp32 = config.residual_in_fp32
        fused_add_norm = config.fused_add_norm
        if fhe_cfg.enabled:
            fused_add_norm = False
        pad_vocab_size_multiple = config.pad_vocab_size_multiple
        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__()
        if vocab_size % pad_vocab_size_multiple != 0:
            vocab_size += pad_vocab_size_multiple - (vocab_size % pad_vocab_size_multiple)
        self.backbone = MixerModel(
            d_model=d_model,
            n_layer=n_layer,
            d_intermediate=d_intermediate,
            vocab_size=vocab_size,
            ssm_cfg=ssm_cfg,
            fhe_cfg=fhe_cfg,
            attn_layer_idx=attn_layer_idx,
            attn_cfg=attn_cfg,
            rms_norm=rms_norm,
            initializer_cfg=initializer_cfg,
            fused_add_norm=fused_add_norm,
            residual_in_fp32=residual_in_fp32,
            **factory_kwargs,
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False, **factory_kwargs)

        # Initialize weights and apply final processing
        self.apply(
            partial(
                _init_weights,
                n_layer=n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )
        self.tie_weights()

    def tie_weights(self):
        if self.config.tie_embeddings:
            self.lm_head.weight = self.backbone.embedding.weight

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.backbone.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)

    def forward(self, input_ids, position_ids=None, inference_params=None, num_last_tokens=0, **mixer_kwargs):
        """
        "position_ids" is just to be compatible with Transformer generation. We don't use it.
        num_last_tokens: if > 0, only return the logits for the last n tokens
        """
        hidden_states = self.backbone(input_ids, inference_params=inference_params, **mixer_kwargs)
        if num_last_tokens > 0:
            hidden_states = hidden_states[:, -num_last_tokens:]
        lm_logits = self.lm_head(hidden_states)
        CausalLMOutput = namedtuple("CausalLMOutput", ["logits"])
        return CausalLMOutput(logits=lm_logits)

    def embed_input_ids_for_encryption(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.backbone.embedding(input_ids)

    def forward_encrypted_hidden(
        self,
        hidden_states: EncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        num_last_tokens: int = 0,
        max_output_features: int | None = None,
    ) -> EncryptedTensor:
        FHEConfig.from_any(self.config.fhe_cfg).require_inference_enabled()
        hidden_states = self.backbone.forward_encrypted_hidden(hidden_states, backend)
        hidden_states = encrypted_last_tokens(hidden_states, num_last_tokens)
        return encrypted_linear_last_dim(
            hidden_states,
            self.lm_head.weight,
            self.lm_head.bias,
            backend,
            max_output_features=max_output_features,
        )

    def forward_packed_encrypted_hidden(
        self,
        hidden_states: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        num_last_tokens: int = 0,
        max_output_features: int | None = None,
        output_chunk_size: int | None = None,
    ) -> PackedEncryptedTensor:
        FHEConfig.from_any(self.config.fhe_cfg).require_inference_enabled()
        hidden_states = self.backbone.forward_packed_encrypted_hidden(hidden_states, backend)
        hidden_states = packed_last_tokens(hidden_states, num_last_tokens, backend)
        return packed_rowwise_linear_to_packed(
            hidden_states,
            self.lm_head.weight,
            self.lm_head.bias,
            backend,
            max_output_features=max_output_features,
            output_chunk_size=output_chunk_size,
        )

    def forward_packed_encrypted_lm_head(
        self,
        hidden_state: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        max_output_features: int | None = None,
        output_chunk_size: int | None = None,
    ) -> PackedEncryptedTensor:
        FHEConfig.from_any(self.config.fhe_cfg).require_inference_enabled()
        if isinstance(hidden_state, torch.Tensor):
            hidden_state = hidden_state.detach().cpu().double()
            if hidden_state.ndim != 1:
                hidden_state = hidden_state.reshape(-1)
            hidden_state = encrypt_packed_tensor(hidden_state, backend)
        return packed_linear_to_packed(
            hidden_state,
            self.lm_head.weight,
            self.lm_head.bias,
            backend,
            max_output_features=max_output_features,
            output_chunk_size=output_chunk_size,
        )

    def train_encrypted_batch(
        self,
        input_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        *,
        hidden_states: torch.Tensor | EncryptedTensor | None = None,
        backend: OpenFHECKKSBackend | None = None,
        lr: float = 1e-3,
        candidate_token_ids: list[int] | None = None,
        update_mode: str = "client_assisted",
        encrypted_state: EncryptedLMHeadState | None = None,
        decrypt_fully_encrypted_to_model: bool = True,
        use_encrypted_backbone: bool = False,
    ):
        fhe_cfg = FHEConfig.from_any(self.config.fhe_cfg)
        fhe_cfg.require_training_enabled()
        if backend is None:
            backend = OpenFHECKKSBackend(fhe_cfg)
        train_cfg = FHELMHeadTrainConfig(
            lr=lr,
            candidate_token_ids=candidate_token_ids,
            update_mode=update_mode,
            decrypt_fully_encrypted_to_model=decrypt_fully_encrypted_to_model,
        )
        train_cfg.validate()

        hidden_source = None
        if hidden_states is None:
            if input_ids is None:
                raise ValueError("input_ids or hidden_states must be provided")
            input_ids = input_ids.detach().long()
            if labels is None:
                if input_ids.shape[-1] < 2:
                    raise ValueError("labels are required when input_ids has fewer than 2 tokens")
                labels = input_ids[:, 1:]
                input_ids = input_ids[:, :-1]
            else:
                labels = labels.detach().long()
            if use_encrypted_backbone:
                embedded = self.embed_input_ids_for_encryption(input_ids)
                hidden_states = self.backbone.forward_encrypted_hidden(embedded, backend)
                hidden_source = "encrypted_backbone_hidden"
            else:
                with torch.no_grad():
                    hidden_states = self.backbone(input_ids).detach().double()
                hidden_source = "plaintext_backbone_hidden_encrypted"
        elif labels is None:
            raise ValueError("labels are required when hidden_states are provided")
        labels = labels.detach().long()

        if update_mode == "client_assisted":
            metrics = train_client_assisted_lm_head_step(
                self.lm_head,
                hidden_states,
                labels,
                backend=backend,
                lr=lr,
                candidate_token_ids=candidate_token_ids,
            )
            if hidden_source is not None:
                metrics.hidden_source = hidden_source
            return metrics
        metrics, state = train_fully_encrypted_lm_head_step(
            self.lm_head,
            hidden_states,
            labels,
            backend=backend,
            lr=lr,
            candidate_token_ids=candidate_token_ids,
            encrypted_state=encrypted_state,
            decrypt_to_model=decrypt_fully_encrypted_to_model,
        )
        if hidden_source is not None:
            metrics.hidden_source = hidden_source
        return metrics, state

    @classmethod
    def from_pretrained(cls, pretrained_model_name, device=None, dtype=None, **kwargs):
        config_data = load_config_hf(pretrained_model_name)
        config = MambaConfig(**config_data)
        model = cls(config, device=device, dtype=dtype, **kwargs)
        model.load_state_dict(load_state_dict_hf(pretrained_model_name, device=device, dtype=dtype))
        return model

    def save_pretrained(self, save_directory):
        """
        Minimal implementation of save_pretrained for MambaLMHeadModel.
        Save the model and its configuration file to a directory.
        """
        # Ensure save_directory exists
        os.makedirs(save_directory, exist_ok=True)

        # Save the model's state_dict
        model_path = os.path.join(save_directory, 'pytorch_model.bin')
        torch.save(self.state_dict(), model_path)

        # Save the configuration of the model
        config_path = os.path.join(save_directory, 'config.json')
        with open(config_path, 'w') as f:
            data = dict(self.config.__dict__)
            data["fhe_cfg"] = FHEConfig.from_any(data.get("fhe_cfg")).to_dict()
            json.dump(data, f, indent=4)
