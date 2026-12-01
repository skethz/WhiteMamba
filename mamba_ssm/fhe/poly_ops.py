from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class DepthTracker:
    budget: int
    depth: int = 0

    def add_mul(self, amount: int = 1) -> None:
        self.depth += amount
        if self.depth > self.budget:
            raise RuntimeError(
                f"FHE multiplicative depth {self.depth} exceeds budget {self.budget}"
            )


def _track_square(tracker: DepthTracker | None) -> None:
    if tracker is not None:
        tracker.add_mul(1)


def poly_silu(x: torch.Tensor, tracker: DepthTracker | None = None) -> torch.Tensor:
    _track_square(tracker)
    return 0.5 * x + 0.25 * x * x


def poly_sigmoid(x: torch.Tensor, tracker: DepthTracker | None = None) -> torch.Tensor:
    return 0.5 + 0.25 * x


def poly_softplus(x: torch.Tensor, tracker: DepthTracker | None = None) -> torch.Tensor:
    _track_square(tracker)
    return 0.6931471805599453 + 0.5 * x + 0.125 * x * x


def poly_exp(x: torch.Tensor, tracker: DepthTracker | None = None) -> torch.Tensor:
    _track_square(tracker)
    return 1.0 + x + 0.5 * x * x


def affine_norm(x: torch.Tensor, weight: torch.Tensor | None = None, bias: torch.Tensor | None = None) -> torch.Tensor:
    if weight is not None:
        x = x * weight
    if bias is not None:
        x = x + bias
    return x


def gated_affine_norm(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor | None = None,
    norm_before_gate: bool = False,
) -> torch.Tensor:
    if norm_before_gate:
        x = affine_norm(x, weight)
        return x * poly_silu(gate)
    x = x * poly_silu(gate)
    return affine_norm(x, weight)


class FHEAffineNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, device=None, dtype=None, **kwargs):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.ones(dim, **factory_kwargs))
        self.bias = nn.Parameter(torch.zeros(dim, **factory_kwargs))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return affine_norm(x, self.weight, self.bias)


def apply_poly_rotary(
    x: torch.Tensor,
    angles: torch.Tensor,
    split_tensor_size: int,
    tracker: DepthTracker | None = None,
) -> torch.Tensor:
    if split_tensor_size <= 1:
        return x
    pair_count = min(split_tensor_size // 2, angles.shape[-1], x.shape[-1] // 2)
    if pair_count <= 0:
        return x
    prefix = x[..., : 2 * pair_count]
    rest = x[..., 2 * pair_count :]
    even = prefix[..., 0::2]
    odd = prefix[..., 1::2]
    theta = angles[..., :pair_count].unsqueeze(2)
    _track_square(tracker)
    cos = 1.0 - 0.5 * theta * theta
    sin = theta
    rot_even = even * cos - odd * sin
    rot_odd = even * sin + odd * cos
    rotated = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
    return torch.cat((rotated, rest), dim=-1)
