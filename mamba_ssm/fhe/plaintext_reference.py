from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from mamba_ssm.fhe.config import FHEConfig
from mamba_ssm.fhe.ckks_backend import CKKSArray, EncryptedTensor, OpenFHECKKSBackend
from mamba_ssm.fhe.packed_ops import (
    PackedEncryptedTensor,
    encrypt_packed_tensor,
    pack_encrypted_scalars,
    packed_depthwise_causal_conv1d,
    packed_get,
    packed_linear_to_packed,
    packed_reshape,
    packed_rowwise_linear_to_packed,
    packed_select,
)
from mamba_ssm.fhe.poly_ops import (
    apply_poly_rotary,
    gated_affine_norm,
    poly_exp,
    poly_sigmoid,
    poly_silu,
    poly_softplus,
)


# Toggle for the contractive-decay clamp in FHEMamba2.forward (see comment there).
CONTRACTIVE_CLAMP = True

# Chunked (SSD-style) evaluation of the FHE-faithful recurrence. Mathematically identical to the
# sequential per-timestep loop (same circuit; only float reassociation differs), but parallel over
# time, which makes training/eval at LM scale feasible. Valid because the decay
# dA = poly_exp(u) = 0.5((u+1)^2 + 1) > 0 for all real u, so cumulative decay products can be
# computed in log space exactly as in Mamba's SSD algorithm.
CHUNKED_SCAN = False
CHUNK_BLOCK = 64


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """Lower-triangular segment sums: out[..., s, z] = sum_{r=z+1..s} x[..., r] (s >= z)."""
    T = x.shape[-1]
    cs = torch.cumsum(x, dim=-1)
    ss = cs[..., :, None] - cs[..., None, :]
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
    return ss.masked_fill(~mask, float("-inf"))


def _chunked_linear_scan(X, logA, B, C, block_len=64):
    """Chunked evaluation of state_t = state_{t-1} * dA_t + X_t (outer) B_t ; y_t = state_t . C_t.

    X: (b, l, h, p) dt-scaled input; logA: (b, l, h) log decay; B, C: (b, l, h, n).
    Mirrors mamba_ssm ssd_minimal; returns Y: (b, l, h, p).
    """
    b, l, h, p = X.shape
    pad = (-l) % block_len
    if pad:
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
        logA = F.pad(logA, (0, 0, 0, pad))
    Xc = rearrange(X, "b (c s) h p -> b c s h p", s=block_len)
    Bc = rearrange(B, "b (c s) h n -> b c s h n", s=block_len)
    Cc = rearrange(C, "b (c s) h n -> b c s h n", s=block_len)
    Ac = rearrange(logA, "b (c s) h -> b h c s", s=block_len)
    A_cumsum = torch.cumsum(Ac, dim=-1)

    # 1) intra-chunk (diagonal blocks)
    Lmat = torch.exp(_segsum(Ac))
    Y_diag = torch.einsum("bcshn,bczhn,bhcsz,bczhp->bcshp", Cc, Bc, Lmat, Xc)
    # 2) per-chunk end states
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum("bczhn,bhcz,bczhp->bchpn", Bc, decay_states, Xc)
    # 3) inter-chunk recurrence -> state at the START of each chunk
    init = torch.zeros_like(states[:, :1])
    states = torch.cat([init, states], dim=1)
    decay_chunk = torch.exp(_segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states = new_states[:, :-1]
    # 4) chunk-start state contribution to outputs
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bcshn,bchpn,bhcs->bcshp", Cc, states, state_decay_out)
    Y = rearrange(Y_diag + Y_off, "b c s h p -> b (c s) h p")
    return Y[:, :l]


def _plain_float(value) -> float:
    if value is None:
        return 0.0
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def _enc_poly_silu(x: CKKSArray, backend: OpenFHECKKSBackend) -> CKKSArray:
    return backend.add(backend.mul_plain(x, 0.5), backend.mul_plain(backend.square(x), 0.25))


def _enc_poly_softplus(x: CKKSArray, backend: OpenFHECKKSBackend) -> CKKSArray:
    y = backend.add_plain(backend.mul_plain(x, 0.5), 0.6931471805599453)
    return backend.add(y, backend.mul_plain(backend.square(x), 0.125))


def _enc_poly_exp(x: CKKSArray, backend: OpenFHECKKSBackend) -> CKKSArray:
    y = backend.add_plain(x, 1.0)
    return backend.add(y, backend.mul_plain(backend.square(x), 0.5))


def _enc_poly_sigmoid(x: CKKSArray, backend: OpenFHECKKSBackend) -> CKKSArray:
    return backend.add_plain(backend.mul_plain(x, 0.25), 0.5)


def _enc_linear(
    inputs: list[CKKSArray],
    weight: torch.Tensor,
    bias,
    backend: OpenFHECKKSBackend,
) -> CKKSArray:
    acc = None
    for value, coeff in zip(inputs, weight):
        coeff = _plain_float(coeff)
        if coeff == 0.0:
            continue
        term = backend.mul_plain(value, coeff)
        acc = term if acc is None else backend.add(acc, term)
    if acc is None:
        acc = backend.encrypt_scalar(0.0)
    if bias is not None:
        acc = backend.add_plain(acc, _plain_float(bias))
    return acc


def _init_dt_bias(size, dt_min, dt_max, dt_init_floor, device=None, dtype=None):
    dt = torch.exp(
        torch.rand(size, device=device, dtype=torch.float32) * (math.log(dt_max) - math.log(dt_min))
        + math.log(dt_min)
    ).clamp(min=dt_init_floor)
    return (dt + torch.log(-torch.expm1(-dt))).to(dtype=dtype)


class FHEWeightlessMamba(nn.Module):
    """A public-coefficient Mamba-style recurrent mixer for FHE experiments.

    The mixer intentionally has no trainable parameters. It keeps Mamba's
    causal convolution, input-selective dt, diagonal state update, skip path,
    and gate, but every coefficient is a fixed public buffer. This makes it a
    useful lower-bound target for encrypted recurrence experiments.
    """

    def __init__(
        self,
        d_model,
        d_state=2,
        d_conv=2,
        dt_bias=0.0,
        dt_scale=0.25,
        gate_scale=1.0,
        state_scale=0.25,
        skip_scale=0.5,
        layer_idx=None,
        fhe_cfg=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if d_model < 1:
            raise ValueError("d_model must be positive")
        if d_state < 1:
            raise ValueError("d_state must be positive")
        if d_conv < 1:
            raise ValueError("d_conv must be positive")
        factory_kwargs = {"device": device, "dtype": dtype}
        self.fhe_cfg = FHEConfig.from_any(fhe_cfg)
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.layer_idx = layer_idx

        conv_kernel = torch.ones(self.d_conv, **factory_kwargs) / float(self.d_conv)
        rates = -torch.linspace(0.05, 0.15, self.d_state, **factory_kwargs)
        basis = torch.arange(1, self.d_state + 1, **factory_kwargs)
        self.register_buffer("conv_kernel", conv_kernel)
        self.register_buffer("A", rates)
        self.register_buffer("B", float(state_scale) / basis)
        self.register_buffer("C", float(state_scale) / basis)
        self.register_buffer("dt_bias", torch.tensor(float(dt_bias), **factory_kwargs))
        self.register_buffer("dt_scale", torch.tensor(float(dt_scale), **factory_kwargs))
        self.register_buffer("gate_scale", torch.tensor(float(gate_scale), **factory_kwargs))
        self.register_buffer("skip_scale", torch.tensor(float(skip_scale), **factory_kwargs))

    def _causal_conv(self, u: torch.Tensor) -> torch.Tensor:
        batch, seqlen, dim = u.shape
        if dim != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {dim}")
        kernel = self.conv_kernel.to(device=u.device, dtype=u.dtype)
        out = torch.zeros_like(u)
        left_pad = self.d_conv - 1
        for t in range(seqlen):
            for k in range(self.d_conv):
                src_t = t + k - left_pad
                if 0 <= src_t < seqlen:
                    out[:, t] = out[:, t] + kernel[k] * u[:, src_t]
        return out

    def forward(self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None):
        seqlen_og = seqlen
        if seqlen is not None:
            batch = u.shape[0] // seqlen
            u = rearrange(u, "(b l) d -> b l d", b=batch, l=seqlen)
        batch, seqlen, dim = u.shape
        if dim != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {dim}")
        x_raw = self._causal_conv(u)
        x = poly_silu(x_raw)
        dt = poly_softplus(x_raw * self.dt_scale.to(dtype=u.dtype) + self.dt_bias.to(dtype=u.dtype))
        gate = poly_silu(u * self.gate_scale.to(dtype=u.dtype))
        A = self.A.to(device=u.device, dtype=u.dtype)
        B = self.B.to(device=u.device, dtype=u.dtype)
        C = self.C.to(device=u.device, dtype=u.dtype)
        skip_scale = self.skip_scale.to(device=u.device, dtype=u.dtype)
        state = u.new_zeros(batch, self.d_model, self.d_state)
        ys = []
        for t in range(seqlen):
            dt_t = dt[:, t].unsqueeze(-1)
            dA = poly_exp(dt_t * A.view(1, 1, self.d_state))
            dBx = x[:, t].unsqueeze(-1) * dt_t * B.view(1, 1, self.d_state)
            state = state * dA + dBx
            y = (state * C.view(1, 1, self.d_state)).sum(dim=-1)
            y = y + skip_scale * x[:, t]
            ys.append(y * gate[:, t])
        y = torch.stack(ys, dim=1)
        if seqlen_og is not None:
            y = rearrange(y, "b l d -> (b l) d")
        return y

    def _encrypted_causal_conv_value(
        self,
        u: EncryptedTensor,
        b: int,
        t: int,
        d: int,
        backend: OpenFHECKKSBackend,
    ) -> CKKSArray:
        acc = None
        kernel = self.conv_kernel.detach().cpu()
        left_pad = self.d_conv - 1
        for k in range(self.d_conv):
            src_t = t + k - left_pad
            if 0 <= src_t < u.shape[1]:
                coeff = _plain_float(kernel[k])
                if coeff == 0.0:
                    continue
                term = backend.mul_plain(u.get(b, src_t, d), coeff)
                acc = term if acc is None else backend.add(acc, term)
        return acc if acc is not None else backend.encrypt_scalar(0.0)

    def forward_encrypted(
        self,
        u: EncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
    ) -> EncryptedTensor:
        if isinstance(u, torch.Tensor):
            u = backend.encrypt_tensor_scalarwise(u)
        batch, seqlen, dim = u.shape
        if dim != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {dim}")

        A = self.A.detach().cpu()
        B = self.B.detach().cpu()
        C = self.C.detach().cpu()
        dt_bias = _plain_float(self.dt_bias)
        dt_scale = _plain_float(self.dt_scale)
        gate_scale = _plain_float(self.gate_scale)
        skip_scale = _plain_float(self.skip_scale)
        state: dict[tuple[int, int, int], CKKSArray] = {}
        values = []
        for b in range(batch):
            for t in range(seqlen):
                for d in range(self.d_model):
                    x_raw = self._encrypted_causal_conv_value(u, b, t, d, backend)
                    x = _enc_poly_silu(x_raw, backend)
                    dt = _enc_poly_softplus(
                        backend.add_plain(backend.mul_plain(x_raw, dt_scale), dt_bias),
                        backend,
                    )
                    gate = _enc_poly_silu(backend.mul_plain(u.get(b, t, d), gate_scale), backend)
                    y = None
                    for n in range(self.d_state):
                        dA = _enc_poly_exp(backend.mul_plain(dt, _plain_float(A[n])), backend)
                        dBx = backend.mul(x, backend.mul_plain(dt, _plain_float(B[n])))
                        key = (b, d, n)
                        prev = state.get(key)
                        state[key] = dBx if prev is None else backend.add(backend.mul(prev, dA), dBx)
                        term = backend.mul_plain(state[key], _plain_float(C[n]))
                        y = term if y is None else backend.add(y, term)
                    skip = backend.mul_plain(x, skip_scale)
                    y = skip if y is None else backend.add(y, skip)
                    values.append(backend.mul(y, gate))
        return EncryptedTensor(values, (batch, seqlen, self.d_model))

    def _packed_get(self, u: PackedEncryptedTensor, t: int, d: int, backend: OpenFHECKKSBackend) -> CKKSArray:
        return packed_get(u, t * self.d_model + d, backend)

    def _packed_causal_conv_value(
        self,
        u: PackedEncryptedTensor,
        t: int,
        d: int,
        backend: OpenFHECKKSBackend,
    ) -> CKKSArray:
        acc = None
        kernel = self.conv_kernel.detach().cpu()
        left_pad = self.d_conv - 1
        for k in range(self.d_conv):
            src_t = t + k - left_pad
            if 0 <= src_t < u.shape[0]:
                coeff = _plain_float(kernel[k])
                if coeff == 0.0:
                    continue
                term = backend.mul_plain(self._packed_get(u, src_t, d, backend), coeff)
                acc = term if acc is None else backend.add(acc, term)
        return acc if acc is not None else backend.encrypt_scalar(0.0)

    def forward_packed_encrypted(
        self,
        u: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        output_chunk_size: int | None = None,
    ) -> PackedEncryptedTensor:
        if isinstance(u, torch.Tensor):
            u = u.detach().cpu().double()
            if u.ndim == 3:
                if u.shape[0] != 1:
                    raise ValueError("forward_packed_encrypted currently supports batch size 1")
                u = u[0]
            if u.ndim != 2:
                raise ValueError(f"Expected input shape (seqlen, d_model), got {tuple(u.shape)}")
            u = encrypt_packed_tensor(u, backend, chunk_size=output_chunk_size)
        elif len(u.shape) == 3:
            if u.shape[0] != 1:
                raise ValueError("forward_packed_encrypted currently supports batch size 1")
            u = packed_reshape(u, (u.shape[1], u.shape[2]))
        if len(u.shape) != 2:
            raise ValueError(f"Expected packed input shape (seqlen, d_model), got {u.shape}")
        seqlen, dim = u.shape
        if dim != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {dim}")
        chunk_size = u.chunk_size if output_chunk_size is None else int(output_chunk_size)
        if chunk_size != u.chunk_size:
            raise ValueError("forward_packed_encrypted currently keeps one chunk size across the mixer")

        A = self.A.detach().cpu()
        B = self.B.detach().cpu()
        C = self.C.detach().cpu()
        dt_bias = _plain_float(self.dt_bias)
        dt_scale = _plain_float(self.dt_scale)
        gate_scale = _plain_float(self.gate_scale)
        skip_scale = _plain_float(self.skip_scale)
        state: dict[tuple[int, int, int], CKKSArray] = {}
        values = []
        for t in range(seqlen):
            for d in range(self.d_model):
                x_raw = self._packed_causal_conv_value(u, t, d, backend)
                x = _enc_poly_silu(x_raw, backend)
                dt = _enc_poly_softplus(
                    backend.add_plain(backend.mul_plain(x_raw, dt_scale), dt_bias),
                    backend,
                )
                gate = _enc_poly_silu(backend.mul_plain(self._packed_get(u, t, d, backend), gate_scale), backend)
                y = None
                for n in range(self.d_state):
                    dA = _enc_poly_exp(backend.mul_plain(dt, _plain_float(A[n])), backend)
                    dBx = backend.mul(x, backend.mul_plain(dt, _plain_float(B[n])))
                    key = (d, n)
                    prev = state.get(key)
                    state[key] = dBx if prev is None else backend.add(backend.mul(prev, dA), dBx)
                    term = backend.mul_plain(state[key], _plain_float(C[n]))
                    y = term if y is None else backend.add(y, term)
                skip = backend.mul_plain(x, skip_scale)
                y = skip if y is None else backend.add(y, skip)
                values.append(backend.mul(y, gate))
        return pack_encrypted_scalars(
            values,
            backend,
            shape=(seqlen, self.d_model),
            output_chunk_size=chunk_size,
        )

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.conv_kernel.device
        dtype = self.conv_kernel.dtype if dtype is None else dtype
        return (
            torch.zeros(batch_size, self.d_model, self.d_conv, device=device, dtype=dtype),
            torch.zeros(batch_size, self.d_model, self.d_state, device=device, dtype=dtype),
        )

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, d_state={self.d_state}, d_conv={self.d_conv}"


class FHEMamba1(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=False,
        layer_idx=None,
        fhe_cfg=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.fhe_cfg = FHEConfig.from_any(fhe_cfg)
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.layer_idx = layer_idx
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=conv_bias,
            **factory_kwargs,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False, **factory_kwargs)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        with torch.no_grad():
            self.dt_proj.bias.copy_(_init_dt_bias(self.d_inner, dt_min, dt_max, dt_init_floor, device, dtype))
        self.dt_proj.bias._no_reinit = True
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device), "n -> d n", d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(A).to(dtype=dtype))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device, dtype=dtype))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **factory_kwargs)

    def forward(self, hidden_states, inference_params=None):
        batch, seqlen, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)
        x = self.conv1d(x.transpose(1, 2)).transpose(1, 2)[:, :seqlen]
        x = poly_silu(x)
        x_dbl = self.x_proj(x.reshape(batch * seqlen, self.d_inner))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.linear(dt, self.dt_proj.weight, self.dt_proj.bias).reshape(batch, seqlen, self.d_inner)
        dt = poly_softplus(dt)
        B = B.reshape(batch, seqlen, self.d_state)
        C = C.reshape(batch, seqlen, self.d_state)
        A = -poly_exp(self.A_log.float()).to(dtype=x.dtype)
        state = x.new_zeros(batch, self.d_inner, self.d_state)
        ys = []
        for t in range(seqlen):
            dt_t = dt[:, t]
            dA = poly_exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))
            dB = dt_t.unsqueeze(-1) * B[:, t].unsqueeze(1)
            state = state * dA + x[:, t].unsqueeze(-1) * dB
            y = (state * C[:, t].unsqueeze(1)).sum(dim=-1)
            y = y + self.D.to(dtype=x.dtype) * x[:, t]
            y = y * poly_silu(z[:, t])
            ys.append(y)
        y = torch.stack(ys, dim=1)
        return self.out_proj(y)

    def forward_encrypted(
        self,
        hidden_states: EncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
    ) -> EncryptedTensor:
        if isinstance(hidden_states, torch.Tensor):
            hidden_states = backend.encrypt_tensor_scalarwise(hidden_states)
        batch, seqlen, dim = hidden_states.shape
        if dim != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {dim}")

        xz = {}
        for b in range(batch):
            for t in range(seqlen):
                inputs = [hidden_states.get(b, t, d) for d in range(self.d_model)]
                for o in range(2 * self.d_inner):
                    bias = None if self.in_proj.bias is None else self.in_proj.bias[o]
                    xz[(b, t, o)] = _enc_linear(inputs, self.in_proj.weight[o], bias, backend)

        conv_x = {}
        conv_weight = self.conv1d.weight.detach().cpu()
        conv_bias = None if self.conv1d.bias is None else self.conv1d.bias.detach().cpu()
        left_pad = self.d_conv - 1
        for b in range(batch):
            for t in range(seqlen):
                for d in range(self.d_inner):
                    acc = None
                    for k in range(self.d_conv):
                        src_t = t + k - left_pad
                        if src_t < 0 or src_t >= seqlen:
                            continue
                        coeff = _plain_float(conv_weight[d, 0, k])
                        if coeff == 0.0:
                            continue
                        term = backend.mul_plain(xz[(b, src_t, d)], coeff)
                        acc = term if acc is None else backend.add(acc, term)
                    if acc is None:
                        acc = backend.encrypt_scalar(0.0)
                    if conv_bias is not None:
                        acc = backend.add_plain(acc, _plain_float(conv_bias[d]))
                    conv_x[(b, t, d)] = _enc_poly_silu(acc, backend)

        x_proj = {}
        for b in range(batch):
            for t in range(seqlen):
                inputs = [conv_x[(b, t, d)] for d in range(self.d_inner)]
                for o in range(self.dt_rank + 2 * self.d_state):
                    x_proj[(b, t, o)] = _enc_linear(inputs, self.x_proj.weight[o], None, backend)

        dt = {}
        B = {}
        C = {}
        for b in range(batch):
            for t in range(seqlen):
                dt_inputs = [x_proj[(b, t, r)] for r in range(self.dt_rank)]
                for d in range(self.d_inner):
                    raw_dt = _enc_linear(dt_inputs, self.dt_proj.weight[d], self.dt_proj.bias[d], backend)
                    dt[(b, t, d)] = _enc_poly_softplus(raw_dt, backend)
                for n in range(self.d_state):
                    B[(b, t, n)] = x_proj[(b, t, self.dt_rank + n)]
                    C[(b, t, n)] = x_proj[(b, t, self.dt_rank + self.d_state + n)]

        A = -poly_exp(self.A_log.float()).detach().cpu()
        D = self.D.detach().cpu()
        state: dict[tuple[int, int, int], CKKSArray] = {}
        y_values = []
        for b in range(batch):
            for t in range(seqlen):
                y_t = []
                for d in range(self.d_inner):
                    for n in range(self.d_state):
                        dA = _enc_poly_exp(backend.mul_plain(dt[(b, t, d)], _plain_float(A[d, n])), backend)
                        dB = backend.mul(dt[(b, t, d)], B[(b, t, n)])
                        input_term = backend.mul(conv_x[(b, t, d)], dB)
                        prev_state = state.get((b, d, n))
                        if prev_state is None:
                            state[(b, d, n)] = input_term
                        else:
                            state[(b, d, n)] = backend.add(backend.mul(prev_state, dA), input_term)

                    y_d = None
                    for n in range(self.d_state):
                        term = backend.mul(state[(b, d, n)], C[(b, t, n)])
                        y_d = term if y_d is None else backend.add(y_d, term)
                    skip = backend.mul_plain(conv_x[(b, t, d)], _plain_float(D[d]))
                    y_d = skip if y_d is None else backend.add(y_d, skip)
                    gate = _enc_poly_silu(xz[(b, t, self.d_inner + d)], backend)
                    y_t.append(backend.mul(y_d, gate))

                for out_d in range(self.d_model):
                    bias = None if self.out_proj.bias is None else self.out_proj.bias[out_d]
                    y_values.append(_enc_linear(y_t, self.out_proj.weight[out_d], bias, backend))

        return EncryptedTensor(y_values, (batch, seqlen, self.d_model))

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        dtype = self.out_proj.weight.dtype if dtype is None else dtype
        return (
            torch.zeros(batch_size, self.d_inner, self.d_conv, device=device, dtype=dtype),
            torch.zeros(batch_size, self.d_inner, self.d_state, device=device, dtype=dtype),
        )


class FHEMamba2(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        conv_init=None,
        expand=2,
        headdim=64,
        d_ssm=None,
        ngroups=1,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        bias=False,
        conv_bias=True,
        chunk_size=256,
        use_mem_eff_path=False,
        layer_idx=None,
        process_group=None,
        sequence_parallel=True,
        fhe_cfg=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if process_group is not None:
            raise NotImplementedError("FHEMamba2 does not support tensor parallel process groups")
        factory_kwargs = {"device": device, "dtype": dtype}
        self.fhe_cfg = FHEConfig.from_any(fhe_cfg)
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = expand * d_model
        self.headdim = headdim
        self.d_ssm = self.d_inner if d_ssm is None else d_ssm
        self.ngroups = ngroups
        assert self.d_ssm % headdim == 0
        self.nheads = self.d_ssm // headdim
        assert self.nheads % ngroups == 0
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.layer_idx = layer_idx
        d_in_proj = 2 * self.d_inner + 2 * ngroups * d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=bias, **factory_kwargs)
        conv_dim = self.d_ssm + 2 * ngroups * d_state
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=d_conv, groups=conv_dim, padding=d_conv - 1, bias=conv_bias, **factory_kwargs)
        if conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -conv_init, conv_init)
        self.dt_bias = nn.Parameter(_init_dt_bias(self.nheads, dt_min, dt_max, dt_init_floor, device, dtype))
        self.dt_bias._no_weight_decay = True
        A = torch.empty(self.nheads, dtype=torch.float32, device=device).uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(A).to(dtype=dtype))
        self.A_log._no_weight_decay = True
        d_shape = self.d_ssm if D_has_hdim else self.nheads
        self.D = nn.Parameter(torch.ones(d_shape, device=device, dtype=dtype))
        self.D._no_weight_decay = True
        self.norm_weight = nn.Parameter(torch.ones(self.d_ssm, **factory_kwargs))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **factory_kwargs)

    def in_proj_packed_encrypted(
        self,
        hidden_state: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        max_output_features: int | None = None,
        output_chunk_size: int | None = None,
    ) -> PackedEncryptedTensor:
        if isinstance(hidden_state, torch.Tensor):
            hidden_state = encrypt_packed_tensor(hidden_state.detach().cpu().double().reshape(-1), backend)
        return packed_linear_to_packed(
            hidden_state,
            self.in_proj.weight,
            self.in_proj.bias,
            backend,
            max_output_features=max_output_features,
            output_chunk_size=output_chunk_size,
        )

    def out_proj_packed_encrypted(
        self,
        hidden_state: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        max_output_features: int | None = None,
        output_chunk_size: int | None = None,
    ) -> PackedEncryptedTensor:
        if isinstance(hidden_state, torch.Tensor):
            hidden_state = encrypt_packed_tensor(hidden_state.detach().cpu().double().reshape(-1), backend)
        return packed_linear_to_packed(
            hidden_state,
            self.out_proj.weight,
            self.out_proj.bias,
            backend,
            max_output_features=max_output_features,
            output_chunk_size=output_chunk_size,
        )

    def xbc_conv_packed_encrypted(
        self,
        projected: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        seqlen: int | None = None,
        output_chunk_size: int | None = None,
        apply_silu: bool = True,
    ) -> PackedEncryptedTensor:
        d_in_proj = self.in_proj.weight.shape[0]
        conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state
        d_mlp = (d_in_proj - 2 * self.d_ssm - 2 * self.ngroups * self.d_state - self.nheads) // 2
        xbc_offset = 2 * d_mlp + self.d_ssm

        if isinstance(projected, torch.Tensor):
            projected = projected.detach().cpu().double()
            if projected.ndim == 1:
                projected = projected.reshape(1, -1)
            projected = encrypt_packed_tensor(projected, backend)
        if len(projected.shape) == 1:
            if projected.logical_size % d_in_proj != 0:
                raise ValueError("Flat projected tensor size is not divisible by in_proj width")
            inferred_seqlen = projected.logical_size // d_in_proj
        elif len(projected.shape) == 2:
            inferred_seqlen = projected.shape[0]
            if projected.shape[1] != d_in_proj:
                raise ValueError(f"Expected projected width {d_in_proj}, got {projected.shape[1]}")
        else:
            raise ValueError(f"Expected projected shape (seqlen, d_in_proj), got {projected.shape}")
        seqlen = inferred_seqlen if seqlen is None else int(seqlen)
        if seqlen != inferred_seqlen:
            raise ValueError(f"seqlen={seqlen} does not match projected shape seqlen={inferred_seqlen}")

        indices = []
        for t in range(seqlen):
            base = t * d_in_proj + xbc_offset
            indices.extend(range(base, base + conv_dim))
        xbc = packed_select(
            projected,
            indices,
            backend,
            shape=(seqlen, conv_dim),
            output_chunk_size=output_chunk_size,
        )
        return packed_depthwise_causal_conv1d(
            xbc,
            self.conv1d.weight,
            self.conv1d.bias,
            backend,
            apply_silu=apply_silu,
        )

    def forward_packed_encrypted(
        self,
        u: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        output_chunk_size: int | None = None,
    ) -> PackedEncryptedTensor:
        if isinstance(u, torch.Tensor):
            u = u.detach().cpu().double()
            if u.ndim == 3:
                if u.shape[0] != 1:
                    raise ValueError("forward_packed_encrypted currently supports batch size 1")
                u = u[0]
            if u.ndim != 2:
                raise ValueError(f"Expected input shape (seqlen, d_model), got {tuple(u.shape)}")
            u = encrypt_packed_tensor(u, backend, chunk_size=output_chunk_size)
        elif len(u.shape) == 3:
            if u.shape[0] != 1:
                raise ValueError("forward_packed_encrypted currently supports batch size 1")
            u = packed_reshape(u, (u.shape[1], u.shape[2]))
        if len(u.shape) != 2:
            raise ValueError(f"Expected packed input shape (seqlen, d_model), got {u.shape}")
        seqlen, dim = u.shape
        if dim != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {dim}")
        chunk_size = u.chunk_size if output_chunk_size is None else int(output_chunk_size)
        if chunk_size != u.chunk_size:
            raise ValueError("forward_packed_encrypted currently keeps one chunk size across the mixer")

        zxbcdt = packed_rowwise_linear_to_packed(
            u,
            self.in_proj.weight,
            self.in_proj.bias,
            backend,
            output_chunk_size=chunk_size,
        )
        xbc = self.xbc_conv_packed_encrypted(
            zxbcdt,
            backend,
            seqlen=seqlen,
            output_chunk_size=chunk_size,
            apply_silu=True,
        )

        d_in_proj = self.in_proj.weight.shape[0]
        d_mlp = (d_in_proj - 2 * self.d_ssm - 2 * self.ngroups * self.d_state - self.nheads) // 2
        z0_offset = 0
        x0_offset = z0_offset + d_mlp
        z_offset = x0_offset + d_mlp
        dt_offset = z_offset + self.d_ssm + self.d_ssm + 2 * self.ngroups * self.d_state
        conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state

        def proj_value(t: int, idx: int) -> CKKSArray:
            return packed_get(zxbcdt, t * d_in_proj + idx, backend)

        def xbc_value(t: int, idx: int) -> CKKSArray:
            return packed_get(xbc, t * conv_dim + idx, backend)

        repeats = self.nheads // self.ngroups
        A = -poly_exp(self.A_log.float()).detach().cpu()
        D = self.D.detach().cpu()
        norm_weight = self.norm_weight.detach().cpu()
        state: dict[tuple[int, int, int], CKKSArray] = {}
        y_inner_values: list[CKKSArray] = []
        for t in range(seqlen):
            dt_values = {}
            dA_values = {}
            for h in range(self.nheads):
                raw_dt = backend.add_plain(proj_value(t, dt_offset + h), _plain_float(self.dt_bias[h]))
                dt_values[h] = _enc_poly_softplus(raw_dt, backend)
                dA_values[h] = _enc_poly_exp(backend.mul_plain(dt_values[h], _plain_float(A[h])), backend)

            y_ssm = []
            for h in range(self.nheads):
                group = h // repeats
                for p in range(self.headdim):
                    x_value = xbc_value(t, h * self.headdim + p)
                    y_hp = None
                    for n in range(self.d_state):
                        b_idx = self.d_ssm + group * self.d_state + n
                        c_idx = self.d_ssm + self.ngroups * self.d_state + group * self.d_state + n
                        dB = backend.mul(dt_values[h], xbc_value(t, b_idx))
                        dBx = backend.mul(dB, x_value)
                        key = (h, p, n)
                        prev = state.get(key)
                        state[key] = dBx if prev is None else backend.add(
                            backend.mul(prev, dA_values[h]), dBx
                        )
                        term = backend.mul(state[key], xbc_value(t, c_idx))
                        y_hp = term if y_hp is None else backend.add(y_hp, term)
                    d_coeff = D[h * self.headdim + p] if self.D_has_hdim else D[h]
                    skip = backend.mul_plain(x_value, _plain_float(d_coeff))
                    y_hp = skip if y_hp is None else backend.add(y_hp, skip)
                    y_ssm.append(y_hp)

            if d_mlp > 0:
                for idx in range(d_mlp):
                    y_inner_values.append(
                        backend.mul(
                            _enc_poly_silu(proj_value(t, z0_offset + idx), backend),
                            proj_value(t, x0_offset + idx),
                        )
                    )
            for idx, value in enumerate(y_ssm):
                gate = proj_value(t, z_offset + idx)
                if self.rmsnorm:
                    if self.norm_before_gate:
                        value = backend.mul_plain(value, _plain_float(norm_weight[idx]))
                        value = backend.mul(value, _enc_poly_silu(gate, backend))
                    else:
                        value = backend.mul(value, _enc_poly_silu(gate, backend))
                        value = backend.mul_plain(value, _plain_float(norm_weight[idx]))
                else:
                    value = backend.mul(value, _enc_poly_silu(gate, backend))
                y_inner_values.append(value)

        y_inner = pack_encrypted_scalars(
            y_inner_values,
            backend,
            shape=(seqlen, self.d_inner),
            output_chunk_size=chunk_size,
        )
        return packed_rowwise_linear_to_packed(
            y_inner,
            self.out_proj.weight,
            self.out_proj.bias,
            backend,
            output_chunk_size=chunk_size,
        )

    def forward(self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None):
        seqlen_og = seqlen
        if seqlen is not None:
            batch = u.shape[0] // seqlen
            u = rearrange(u, "(b l) d -> b l d", l=seqlen)
        batch, seqlen, _ = u.shape
        zxbcdt = self.in_proj(u)
        d_mlp = (zxbcdt.shape[-1] - 2 * self.d_ssm - 2 * self.ngroups * self.d_state - self.nheads) // 2
        z0, x0, z, xBC, dt = torch.split(
            zxbcdt,
            [d_mlp, d_mlp, self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state, self.nheads],
            dim=-1,
        )
        xBC = self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, :seqlen]
        xBC = poly_silu(xBC)
        x, B, C = torch.split(xBC, [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)
        B = rearrange(B, "b l (g n) -> b l g n", g=self.ngroups, n=self.d_state)
        C = rearrange(C, "b l (g n) -> b l g n", g=self.ngroups, n=self.d_state)
        repeats = self.nheads // self.ngroups
        B = repeat(B, "b l g n -> b l (g r) n", r=repeats)
        C = repeat(C, "b l g n -> b l (g r) n", r=repeats)
        dt = poly_softplus(dt + self.dt_bias)
        A = -poly_exp(self.A_log.float()).to(dtype=x.dtype)
        # Contractive decay: exp(dt*A) is always <=1 for dt>0, A<0, so clamping is a no-op
        # for the exact function and only suppresses polynomial-approximation overshoot that
        # would make the recurrence non-contractive (state explosion). The encrypted path has
        # no clamp, so set CONTRACTIVE_CLAMP=False to verify exact sim==encrypted equivalence
        # (valid when the clamp is inactive, i.e. dt*A stays in [-2, 0] for poly_exp).
        dA_all = poly_exp(dt * A.view(1, 1, -1))  # (batch, seqlen, nheads), elementwise
        if CONTRACTIVE_CLAMP:
            dA_all = dA_all.clamp(max=1.0)
        if self.D_has_hdim:
            D = rearrange(self.D.to(dtype=x.dtype), "(h p) -> h p", p=self.headdim)
        else:
            D = self.D.to(dtype=x.dtype).unsqueeze(-1)
        if CHUNKED_SCAN:
            # Same recurrence evaluated chunk-parallel (see _chunked_linear_scan).
            X_in = dt.unsqueeze(-1) * x  # (b, l, h, p)
            logA = torch.log(dA_all.clamp_min(1e-12))
            y = _chunked_linear_scan(X_in, logA, B, C, block_len=CHUNK_BLOCK)
            y = y + D.unsqueeze(0).unsqueeze(0) * x
        else:
            state = x.new_zeros(batch, self.nheads, self.headdim, self.d_state)
            ys = []
            for t in range(seqlen):
                dt_t = dt[:, t]
                dA = dA_all[:, t][:, :, None, None]
                dBx = dt_t[:, :, None, None] * B[:, t, :, None, :] * x[:, t, :, :, None]
                state = state * dA + dBx
                y = (state * C[:, t, :, None, :]).sum(dim=-1)
                y = y + D.unsqueeze(0) * x[:, t]
                ys.append(y)
            y = torch.stack(ys, dim=1)
        y = rearrange(y, "b l h p -> b l (h p)")
        if self.rmsnorm:
            y = gated_affine_norm(y, z, self.norm_weight, self.norm_before_gate)
        else:
            y = y * poly_silu(z)
        if d_mlp > 0:
            y = torch.cat([poly_silu(z0) * x0, y], dim=-1)
        if seqlen_og is not None:
            y = rearrange(y, "b l d -> (b l) d")
        return self.out_proj(y)

    def forward_encrypted(
        self,
        u: EncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
    ) -> EncryptedTensor:
        if isinstance(u, torch.Tensor):
            u = backend.encrypt_tensor_scalarwise(u)
        batch, seqlen, dim = u.shape
        if dim != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {dim}")

        zxbcdt = {}
        d_in_proj = self.in_proj.weight.shape[0]
        for b in range(batch):
            for t in range(seqlen):
                inputs = [u.get(b, t, d) for d in range(self.d_model)]
                for o in range(d_in_proj):
                    bias = None if self.in_proj.bias is None else self.in_proj.bias[o]
                    zxbcdt[(b, t, o)] = _enc_linear(inputs, self.in_proj.weight[o], bias, backend)

        d_mlp = (d_in_proj - 2 * self.d_ssm - 2 * self.ngroups * self.d_state - self.nheads) // 2
        z0_offset = 0
        x0_offset = z0_offset + d_mlp
        z_offset = x0_offset + d_mlp
        xbc_offset = z_offset + self.d_ssm
        dt_offset = xbc_offset + self.d_ssm + 2 * self.ngroups * self.d_state

        xbc = {}
        conv_weight = self.conv1d.weight.detach().cpu()
        conv_bias = None if self.conv1d.bias is None else self.conv1d.bias.detach().cpu()
        conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state
        left_pad = self.d_conv - 1
        for b in range(batch):
            for t in range(seqlen):
                for channel in range(conv_dim):
                    acc = None
                    for k in range(self.d_conv):
                        src_t = t + k - left_pad
                        if src_t < 0 or src_t >= seqlen:
                            continue
                        coeff = _plain_float(conv_weight[channel, 0, k])
                        if coeff == 0.0:
                            continue
                        term = backend.mul_plain(zxbcdt[(b, src_t, xbc_offset + channel)], coeff)
                        acc = term if acc is None else backend.add(acc, term)
                    if acc is None:
                        acc = backend.encrypt_scalar(0.0)
                    if conv_bias is not None:
                        acc = backend.add_plain(acc, _plain_float(conv_bias[channel]))
                    xbc[(b, t, channel)] = _enc_poly_silu(acc, backend)

        repeats = self.nheads // self.ngroups
        A = -poly_exp(self.A_log.float()).detach().cpu()
        D = self.D.detach().cpu()
        norm_weight = self.norm_weight.detach().cpu()
        state: dict[tuple[int, int, int, int], CKKSArray] = {}
        y_values = []
        for b in range(batch):
            for t in range(seqlen):
                y_ssm = []
                dt_values = {}
                for h in range(self.nheads):
                    raw_dt = backend.add_plain(zxbcdt[(b, t, dt_offset + h)], _plain_float(self.dt_bias[h]))
                    dt_values[h] = _enc_poly_softplus(raw_dt, backend)
                for h in range(self.nheads):
                    group = h // repeats
                    for p in range(self.headdim):
                        x_value = xbc[(b, t, h * self.headdim + p)]
                        y_hp = None
                        for n in range(self.d_state):
                            b_idx = self.d_ssm + group * self.d_state + n
                            c_idx = self.d_ssm + self.ngroups * self.d_state + group * self.d_state + n
                            dA = _enc_poly_exp(
                                backend.mul_plain(dt_values[h], _plain_float(A[h])),
                                backend,
                            )
                            dB = backend.mul(dt_values[h], xbc[(b, t, b_idx)])
                            dBx = backend.mul(dB, x_value)
                            prev = state.get((b, h, p, n))
                            state[(b, h, p, n)] = dBx if prev is None else backend.add(
                                backend.mul(prev, dA), dBx
                            )
                            term = backend.mul(state[(b, h, p, n)], xbc[(b, t, c_idx)])
                            y_hp = term if y_hp is None else backend.add(y_hp, term)
                        d_coeff = D[h * self.headdim + p] if self.D_has_hdim else D[h]
                        skip = backend.mul_plain(x_value, _plain_float(d_coeff))
                        y_hp = skip if y_hp is None else backend.add(y_hp, skip)
                        y_ssm.append(y_hp)

                y_inner = []
                if d_mlp > 0:
                    for idx in range(d_mlp):
                        y_inner.append(
                            backend.mul(
                                _enc_poly_silu(zxbcdt[(b, t, z0_offset + idx)], backend),
                                zxbcdt[(b, t, x0_offset + idx)],
                            )
                        )
                for idx, value in enumerate(y_ssm):
                    gate = zxbcdt[(b, t, z_offset + idx)]
                    if self.rmsnorm:
                        if self.norm_before_gate:
                            value = backend.mul_plain(value, _plain_float(norm_weight[idx]))
                            value = backend.mul(value, _enc_poly_silu(gate, backend))
                        else:
                            value = backend.mul(value, _enc_poly_silu(gate, backend))
                            value = backend.mul_plain(value, _plain_float(norm_weight[idx]))
                    else:
                        value = backend.mul(value, _enc_poly_silu(gate, backend))
                    y_inner.append(value)

                for out_d in range(self.d_model):
                    bias = None if self.out_proj.bias is None else self.out_proj.bias[out_d]
                    y_values.append(_enc_linear(y_inner, self.out_proj.weight[out_d], bias, backend))
        return EncryptedTensor(y_values, (batch, seqlen, self.d_model))

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        dtype = self.out_proj.weight.dtype if dtype is None else dtype
        return (
            torch.zeros(batch_size, self.conv1d.weight.shape[0], self.d_conv, device=device, dtype=dtype),
            torch.zeros(batch_size, self.nheads, self.headdim, self.d_state, device=device, dtype=dtype),
        )


class FHEMamba3(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=128,
        expand=2,
        headdim=64,
        ngroups=1,
        rope_fraction=0.5,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        A_floor=1e-4,
        is_outproj_norm=False,
        is_mimo=False,
        mimo_rank=4,
        chunk_size=64,
        dropout=0.0,
        layer_idx=None,
        n_layer=None,
        fhe_cfg=None,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.fhe_cfg = FHEConfig.from_any(fhe_cfg)
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.headdim = headdim
        self.layer_idx = layer_idx
        self.A_floor = A_floor
        self.is_outproj_norm = is_outproj_norm
        self.is_mimo = is_mimo
        self.mimo_rank = mimo_rank if is_mimo else 1
        self.d_inner = expand * d_model
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim
        self.num_bc_heads = ngroups
        assert self.nheads % ngroups == 0
        self.rotary_dim_divisor = int(2 / rope_fraction)
        self.split_tensor_size = int(d_state * rope_fraction)
        if self.split_tensor_size % 2 != 0:
            self.split_tensor_size -= 1
        self.num_rope_angles = max(1, self.split_tensor_size // 2)
        d_in_proj = 2 * self.d_inner + 2 * d_state * ngroups * self.mimo_rank + 3 * self.nheads + self.num_rope_angles
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False, **factory_kwargs)
        self.dt_bias = nn.Parameter(_init_dt_bias(self.nheads, dt_min, dt_max, dt_init_floor, device, dtype))
        self.dt_bias._no_weight_decay = True
        self.B_bias = nn.Parameter(torch.ones((self.nheads, self.mimo_rank, d_state), dtype=torch.float32, device=device))
        self.C_bias = nn.Parameter(torch.ones((self.nheads, self.mimo_rank, d_state), dtype=torch.float32, device=device))
        if self.is_mimo:
            self.mimo_x = nn.Parameter(torch.ones(self.nheads, self.mimo_rank, headdim, device=device, dtype=dtype) / self.mimo_rank)
            self.mimo_z = nn.Parameter(torch.ones(self.nheads, self.mimo_rank, headdim, device=device, dtype=dtype))
            self.mimo_o = nn.Parameter(torch.ones(self.nheads, self.mimo_rank, headdim, device=device, dtype=dtype) / self.mimo_rank)
        self.D = nn.Parameter(torch.ones(self.nheads, device=device, dtype=dtype))
        self.D._no_weight_decay = True
        self.norm_weight = nn.Parameter(torch.ones(self.d_inner, **factory_kwargs))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False, **factory_kwargs)

    def in_proj_packed_encrypted(
        self,
        hidden_state: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        max_output_features: int | None = None,
        output_chunk_size: int | None = None,
    ) -> PackedEncryptedTensor:
        if isinstance(hidden_state, torch.Tensor):
            hidden_state = encrypt_packed_tensor(hidden_state.detach().cpu().double().reshape(-1), backend)
        return packed_linear_to_packed(
            hidden_state,
            self.in_proj.weight,
            self.in_proj.bias,
            backend,
            max_output_features=max_output_features,
            output_chunk_size=output_chunk_size,
        )

    def out_proj_packed_encrypted(
        self,
        hidden_state: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        max_output_features: int | None = None,
        output_chunk_size: int | None = None,
    ) -> PackedEncryptedTensor:
        if isinstance(hidden_state, torch.Tensor):
            hidden_state = encrypt_packed_tensor(hidden_state.detach().cpu().double().reshape(-1), backend)
        return packed_linear_to_packed(
            hidden_state,
            self.out_proj.weight,
            self.out_proj.bias,
            backend,
            max_output_features=max_output_features,
            output_chunk_size=output_chunk_size,
        )

    def forward_packed_encrypted(
        self,
        u: PackedEncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
        *,
        output_chunk_size: int | None = None,
    ) -> PackedEncryptedTensor:
        if isinstance(u, torch.Tensor):
            u = u.detach().cpu().double()
            if u.ndim == 3:
                if u.shape[0] != 1:
                    raise ValueError("forward_packed_encrypted currently supports batch size 1")
                u = u[0]
            if u.ndim != 2:
                raise ValueError(f"Expected input shape (seqlen, d_model), got {tuple(u.shape)}")
            u = encrypt_packed_tensor(u, backend, chunk_size=output_chunk_size)
        elif len(u.shape) == 3:
            if u.shape[0] != 1:
                raise ValueError("forward_packed_encrypted currently supports batch size 1")
            u = packed_reshape(u, (u.shape[1], u.shape[2]))
        if len(u.shape) != 2:
            raise ValueError(f"Expected packed input shape (seqlen, d_model), got {u.shape}")
        seqlen, dim = u.shape
        if dim != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {dim}")
        chunk_size = u.chunk_size if output_chunk_size is None else int(output_chunk_size)
        if chunk_size != u.chunk_size:
            raise ValueError("forward_packed_encrypted currently keeps one chunk size across the mixer")

        proj = packed_rowwise_linear_to_packed(
            u,
            self.in_proj.weight,
            self.in_proj.bias,
            backend,
            output_chunk_size=chunk_size,
        )
        d_proj = self.in_proj.weight.shape[0]

        z_offset = 0
        x_offset = z_offset + self.d_inner
        b_offset = x_offset + self.d_inner
        c_offset = b_offset + self.d_state * self.num_bc_heads * self.mimo_rank
        dt_offset = c_offset + self.d_state * self.num_bc_heads * self.mimo_rank
        a_offset = dt_offset + self.nheads
        trap_offset = a_offset + self.nheads
        angle_offset = trap_offset + self.nheads
        repeats = self.nheads // self.num_bc_heads
        B_bias = self.B_bias.detach().cpu()
        C_bias = self.C_bias.detach().cpu()
        D = self.D.detach().cpu()
        norm_weight = self.norm_weight.detach().cpu()

        def proj_value(t: int, idx: int) -> CKKSArray:
            return packed_get(proj, t * d_proj + idx, backend)

        def raw_bc(offset: int, t: int, r: int, h: int, n: int) -> CKKSArray:
            group = h // repeats
            raw_idx = r * self.num_bc_heads * self.d_state + group * self.d_state + n
            return proj_value(t, offset + raw_idx)

        def rotated_bc(offset: int, bias: torch.Tensor, t: int, r: int, h: int, n: int) -> CKKSArray:
            pair_count = min(self.split_tensor_size // 2, self.num_rope_angles, self.d_state // 2)
            if n < 2 * pair_count:
                pair = n // 2
                even = raw_bc(offset, t, r, h, 2 * pair)
                odd = raw_bc(offset, t, r, h, 2 * pair + 1)
                theta = proj_value(t, angle_offset + pair)
                cos = backend.add_plain(backend.mul_plain(backend.square(theta), -0.5), 1.0)
                if n % 2 == 0:
                    value = backend.sub(backend.mul(even, cos), backend.mul(odd, theta))
                else:
                    value = backend.add(backend.mul(even, theta), backend.mul(odd, cos))
            else:
                value = raw_bc(offset, t, r, h, n)
            return backend.add_plain(value, _plain_float(bias[h, r, n]))

        state: dict[tuple[int, int, int, int], CKKSArray] = {}
        y_values: list[CKKSArray] = []
        for t in range(seqlen):
            dt = {}
            A = {}
            trap = {}
            dA = {}
            for h in range(self.nheads):
                dt[h] = _enc_poly_softplus(
                    backend.add_plain(proj_value(t, dt_offset + h), _plain_float(self.dt_bias[h])),
                    backend,
                )
                A[h] = backend.neg(_enc_poly_softplus(proj_value(t, a_offset + h), backend))
                trap[h] = _enc_poly_sigmoid(proj_value(t, trap_offset + h), backend)
                dA[h] = _enc_poly_exp(backend.mul(dt[h], A[h]), backend)

            for h in range(self.nheads):
                for p in range(self.headdim):
                    y_hp = None
                    for r in range(self.mimo_rank):
                        x_r = proj_value(t, x_offset + h * self.headdim + p)
                        z_r = proj_value(t, z_offset + h * self.headdim + p)
                        out_coeff = 1.0
                        if self.is_mimo:
                            x_r = backend.mul_plain(x_r, _plain_float(self.mimo_x[h, r, p]))
                            z_r = backend.mul_plain(z_r, _plain_float(self.mimo_z[h, r, p]))
                            out_coeff = _plain_float(self.mimo_o[h, r, p])
                        y_r = None
                        for n in range(self.d_state):
                            B = rotated_bc(b_offset, B_bias, t, r, h, n)
                            C = rotated_bc(c_offset, C_bias, t, r, h, n)
                            dBx = backend.mul(backend.mul(dt[h], B), x_r)
                            key = (r, h, p, n)
                            prev = state.get(key)
                            state[key] = dBx if prev is None else backend.add(backend.mul(prev, dA[h]), dBx)
                            term = backend.mul(state[key], C)
                            y_r = term if y_r is None else backend.add(y_r, term)
                        skip = backend.mul_plain(x_r, _plain_float(D[h]))
                        y_r = skip if y_r is None else backend.add(y_r, skip)
                        y_r = backend.mul(y_r, trap[h])
                        y_r = backend.mul(y_r, _enc_poly_silu(z_r, backend))
                        y_r = backend.mul_plain(y_r, out_coeff)
                        y_hp = y_r if y_hp is None else backend.add(y_hp, y_r)
                    if self.is_outproj_norm:
                        y_hp = backend.mul_plain(y_hp, _plain_float(norm_weight[h * self.headdim + p]))
                    y_values.append(y_hp)

        y = pack_encrypted_scalars(
            y_values,
            backend,
            shape=(seqlen, self.d_inner),
            output_chunk_size=chunk_size,
        )
        return packed_rowwise_linear_to_packed(
            y,
            self.out_proj.weight,
            self.out_proj.bias,
            backend,
            output_chunk_size=chunk_size,
        )

    def forward(self, u, seq_idx=None, cu_seqlens=None, inference_params=None):
        batch, seqlen, _ = u.shape
        proj = self.in_proj(u)
        z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(
            proj,
            [
                self.d_inner,
                self.d_inner,
                self.d_state * self.num_bc_heads * self.mimo_rank,
                self.d_state * self.num_bc_heads * self.mimo_rank,
                self.nheads,
                self.nheads,
                self.nheads,
                self.num_rope_angles,
            ],
            dim=-1,
        )
        z = rearrange(z, "b l (h p) -> b l h p", p=self.headdim)
        x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)
        B = rearrange(B, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)
        C = rearrange(C, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)
        repeats = self.nheads // self.num_bc_heads
        B = repeat(B, "b l r g n -> b l r (g q) n", q=repeats)
        C = repeat(C, "b l r g n -> b l r (g q) n", q=repeats)
        angles = angles.unsqueeze(-2).expand(-1, -1, self.nheads, -1)
        B = apply_poly_rotary(B, angles, self.split_tensor_size)
        C = apply_poly_rotary(C, angles, self.split_tensor_size)
        B = B + rearrange(self.B_bias.to(dtype=B.dtype), "h r n -> 1 1 r h n")
        C = C + rearrange(self.C_bias.to(dtype=C.dtype), "h r n -> 1 1 r h n")
        dt = poly_softplus(dd_dt + self.dt_bias)
        A = -poly_softplus(dd_A.float()).to(dtype=x.dtype)
        trap = poly_sigmoid(trap).to(dtype=x.dtype)
        if self.is_mimo:
            x_r = x.unsqueeze(2) * rearrange(self.mimo_x, "h r p -> 1 1 r h p")
            z_r = z.unsqueeze(2) * rearrange(self.mimo_z, "h r p -> 1 1 r h p")
            outproj = rearrange(self.mimo_o, "h r p -> 1 r h p")
        else:
            x_r = x.unsqueeze(2)
            z_r = z.unsqueeze(2)
            outproj = x.new_ones(1, 1, self.nheads, self.headdim)
        state = x.new_zeros(batch, self.mimo_rank, self.nheads, self.headdim, self.d_state)
        ys = []
        for t in range(seqlen):
            dA = poly_exp(dt[:, t, :, None, None].unsqueeze(1) * A[:, t, :, None, None].unsqueeze(1))
            dBx = dt[:, t, :, None, None].unsqueeze(1) * B[:, t, :, :, None, :] * x_r[:, t, :, :, :, None]
            state = state * dA + dBx
            y_r = (state * C[:, t, :, :, None, :]).sum(dim=-1)
            y_r = y_r + self.D.to(dtype=x.dtype).view(1, 1, self.nheads, 1) * x_r[:, t]
            y_r = y_r * trap[:, t, None, :, None]
            y_r = y_r * poly_silu(z_r[:, t])
            y = (y_r * outproj).sum(dim=1)
            ys.append(y)
        y = rearrange(torch.stack(ys, dim=1), "b l h p -> b l (h p)")
        if self.is_outproj_norm:
            y = y * self.norm_weight
        return self.out_proj(y)

    def forward_encrypted(
        self,
        u: EncryptedTensor | torch.Tensor,
        backend: OpenFHECKKSBackend,
    ) -> EncryptedTensor:
        if isinstance(u, torch.Tensor):
            u = backend.encrypt_tensor_scalarwise(u)
        batch, seqlen, dim = u.shape
        if dim != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {dim}")

        proj = {}
        d_proj = self.in_proj.weight.shape[0]
        for b in range(batch):
            for t in range(seqlen):
                inputs = [u.get(b, t, d) for d in range(self.d_model)]
                for o in range(d_proj):
                    proj[(b, t, o)] = _enc_linear(inputs, self.in_proj.weight[o], None, backend)

        z_offset = 0
        x_offset = z_offset + self.d_inner
        b_offset = x_offset + self.d_inner
        c_offset = b_offset + self.d_state * self.num_bc_heads * self.mimo_rank
        dt_offset = c_offset + self.d_state * self.num_bc_heads * self.mimo_rank
        a_offset = dt_offset + self.nheads
        trap_offset = a_offset + self.nheads
        angle_offset = trap_offset + self.nheads
        repeats = self.nheads // self.num_bc_heads
        B_bias = self.B_bias.detach().cpu()
        C_bias = self.C_bias.detach().cpu()
        D = self.D.detach().cpu()
        norm_weight = self.norm_weight.detach().cpu()

        def raw_bc(offset, b, t, r, h, n):
            group = h // repeats
            raw_idx = r * self.num_bc_heads * self.d_state + group * self.d_state + n
            return proj[(b, t, offset + raw_idx)]

        def rotated_bc(offset, bias, b, t, r, h, n):
            pair_count = min(self.split_tensor_size // 2, self.num_rope_angles, self.d_state // 2)
            if n < 2 * pair_count:
                pair = n // 2
                even = raw_bc(offset, b, t, r, h, 2 * pair)
                odd = raw_bc(offset, b, t, r, h, 2 * pair + 1)
                theta = proj[(b, t, angle_offset + pair)]
                cos = backend.add_plain(backend.mul_plain(backend.square(theta), -0.5), 1.0)
                if n % 2 == 0:
                    value = backend.sub(backend.mul(even, cos), backend.mul(odd, theta))
                else:
                    value = backend.add(backend.mul(even, theta), backend.mul(odd, cos))
            else:
                value = raw_bc(offset, b, t, r, h, n)
            return backend.add_plain(value, _plain_float(bias[h, r, n]))

        state: dict[tuple[int, int, int, int, int], CKKSArray] = {}
        y_values = []
        for b in range(batch):
            for t in range(seqlen):
                dt = {}
                A = {}
                trap = {}
                for h in range(self.nheads):
                    dt[h] = _enc_poly_softplus(
                        backend.add_plain(proj[(b, t, dt_offset + h)], _plain_float(self.dt_bias[h])),
                        backend,
                    )
                    A[h] = backend.neg(_enc_poly_softplus(proj[(b, t, a_offset + h)], backend))
                    trap[h] = _enc_poly_sigmoid(proj[(b, t, trap_offset + h)], backend)

                y_flat = []
                for h in range(self.nheads):
                    for p in range(self.headdim):
                        y_hp = None
                        for r in range(self.mimo_rank):
                            x_r = proj[(b, t, x_offset + h * self.headdim + p)]
                            z_r = proj[(b, t, z_offset + h * self.headdim + p)]
                            out_coeff = 1.0
                            if self.is_mimo:
                                x_r = backend.mul_plain(x_r, _plain_float(self.mimo_x[h, r, p]))
                                z_r = backend.mul_plain(z_r, _plain_float(self.mimo_z[h, r, p]))
                                out_coeff = _plain_float(self.mimo_o[h, r, p])
                            y_r = None
                            dA = _enc_poly_exp(backend.mul(dt[h], A[h]), backend)
                            for n in range(self.d_state):
                                B = rotated_bc(b_offset, B_bias, b, t, r, h, n)
                                C = rotated_bc(c_offset, C_bias, b, t, r, h, n)
                                dBx = backend.mul(backend.mul(dt[h], B), x_r)
                                prev = state.get((b, r, h, p, n))
                                state[(b, r, h, p, n)] = dBx if prev is None else backend.add(
                                    backend.mul(prev, dA), dBx
                                )
                                term = backend.mul(state[(b, r, h, p, n)], C)
                                y_r = term if y_r is None else backend.add(y_r, term)
                            skip = backend.mul_plain(x_r, _plain_float(D[h]))
                            y_r = skip if y_r is None else backend.add(y_r, skip)
                            y_r = backend.mul(y_r, trap[h])
                            y_r = backend.mul(y_r, _enc_poly_silu(z_r, backend))
                            y_r = backend.mul_plain(y_r, out_coeff)
                            y_hp = y_r if y_hp is None else backend.add(y_hp, y_r)
                        if self.is_outproj_norm:
                            y_hp = backend.mul_plain(y_hp, _plain_float(norm_weight[h * self.headdim + p]))
                        y_flat.append(y_hp)

                for out_d in range(self.d_model):
                    y_values.append(_enc_linear(y_flat, self.out_proj.weight[out_d], None, backend))
        return EncryptedTensor(y_values, (batch, seqlen, self.d_model))

    def allocate_inference_cache(self, batch_size, max_seqlen, device=None, dtype=None, inplace_state=None, **kwargs):
        device = self.out_proj.weight.device if device is None else device
        dtype = self.out_proj.weight.dtype if dtype is None else dtype
        return (
            torch.zeros(batch_size, self.nheads, self.num_rope_angles, device=device, dtype=torch.float32),
            torch.zeros(batch_size, self.mimo_rank, self.nheads, self.headdim, self.d_state, device=device, dtype=dtype),
            torch.zeros(batch_size, self.mimo_rank, self.nheads, self.d_state, device=device, dtype=dtype),
            torch.zeros(batch_size, self.nheads, self.headdim, device=device, dtype=dtype),
        )
