#!/usr/bin/env python3
"""WhiteMamba accuracy vs. polynomial-approximation degree (and its multiplicative-depth cost).

Keeps a fine-tuned mamba2-130m SST-2 classifier fixed and replaces the FHEMamba2
nonlinearities (SiLU, softplus, exp) with range-calibrated Chebyshev approximations of
configurable degree, with input clamping to the calibration range (the standard FHE-friendly
construction). Degree-2 diverges (NaN) on the deep pretrained model; this sweep finds the degree
needed to recover accuracy and reports the multiplicative depth that degree costs.

Usage:
  python tools/fhe_poly_degree_sweep.py --ckpt checkpoints/sst2_mamba2_130m \
      --degrees 2,4,8,16,32 --calib 256 --report-json checkpoints/sst2_poly_degree_sweep.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import os as _os
import torch
import torch.nn.functional as F

sys.path.insert(0, "tools")
import fhe_sst2_classifier as C  # noqa: E402
import mamba_ssm.fhe.plaintext_reference as PR  # noqa: E402
import mamba_ssm.fhe.poly_ops as PO  # noqa: E402


# ---- exact references (numpy, for fitting; torch, for recording) ----
def silu_np(x):
    return x / (1.0 + np.exp(-x))


def softplus_np(x):
    return np.logaddexp(0.0, x)


def exp_np(x):
    return np.exp(x)


NP_FN = {"silu": silu_np, "softplus": softplus_np, "exp": exp_np}
TORCH_FN = {"silu": F.silu, "softplus": F.softplus, "exp": torch.exp}


def make_cheb(name, deg, lo, hi, device, margin=0.05):
    """Degree-`deg` Chebyshev approx of NP_FN[name] on [lo,hi], clamped, evaluated in torch.

    Coefficients live on `device` (built once) to avoid a per-call host->device copy.
    """
    span = max(hi - lo, 1e-3)
    a, b = lo - margin * span, hi + margin * span
    if _os.environ.get("WM_FHEFIT", "0") == "1":
        # Match whitemamba_nlayer.cpp::chebCoeffs exactly: interpolate at
        # Chebyshev-Gauss nodes and convert its c0/2 convention to the
        # chebval-style convention used by the evaluator below.
        n_nodes = deg + 1
        theta = np.pi * (np.arange(n_nodes) + 0.5) / n_nodes
        nodes = 0.5 * (b - a) * np.cos(theta) + 0.5 * (a + b)
        values = NP_FN[name](nodes)
        coeffs = np.array([
            (2.0 / n_nodes) * float(np.sum(values * np.cos(k * theta)))
            for k in range(deg + 1)
        ])
        coeffs[0] *= 0.5
    else:
        grid = np.linspace(a, b, 6000)
        t = (2 * grid - (a + b)) / (b - a)
        coeffs = np.polynomial.chebyshev.chebfit(t, NP_FN[name](grid), deg)
    cf = torch.tensor(coeffs, dtype=torch.float32, device=device)
    a_t = float(a)
    b_t = float(b)

    def g(x):
        tt = ((2 * x - (a_t + b_t)) / (b_t - a_t)).clamp(-1.0, 1.0)  # clamp input to [a,b]
        two_t = 2 * tt
        d0 = torch.zeros_like(tt)
        d1 = torch.zeros_like(tt)
        for k in range(len(cf) - 1, 0, -1):
            d0, d1 = two_t * d0 - d1 + cf[k], d0
        return tt * d0 - d1 + cf[0]

    return g


class RangeRecorder:
    """Patches PR/PO nonlinearities with exact fns that record input ranges."""

    def __init__(self):
        self.lo = {k: math.inf for k in TORCH_FN}
        self.hi = {k: -math.inf for k in TORCH_FN}

    def _wrap(self, name):
        fn = TORCH_FN[name]

        def w(x):
            with torch.no_grad():
                self.lo[name] = min(self.lo[name], float(x.min()))
                self.hi[name] = max(self.hi[name], float(x.max()))
            return fn(x)

        return w

    def install(self):
        for name in TORCH_FN:
            w = self._wrap(name)
            setattr(PR, f"poly_{name}", w)
            setattr(PO, f"poly_{name}", w)


def install_degree(deg, ranges, device):
    for name in TORCH_FN:
        lo, hi = ranges[name]
        g = make_cheb(name, deg, lo, hi, device)
        setattr(PR, f"poly_{name}", g)
        setattr(PO, f"poly_{name}", g)


def install_real_rmsnorm():
    """Restore true RMS normalization (block + gated output), which the FHE path drops.

    Without this the residual stream of a deep pretrained model diverges regardless of
    nonlinearity degree. Note: a real FHE deployment must approximate this inverse-sqrt
    (Newton/Goldschmidt), which itself costs multiplicative depth.
    """
    eps = 1e-5

    def real_block_norm(self, x):
        x = x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)) * self.weight

    PO.FHEAffineNorm.forward = real_block_norm

    def real_gated(x, gate, weight=None, norm_before_gate=False):
        x = x * F.silu(gate)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return x * weight if weight is not None else x

    PR.gated_affine_norm = real_gated


def ps_depth(deg):
    """Multiplicative depth to evaluate a degree-`deg` poly (Paterson-Stockmeyer ~ ceil(log2 deg))."""
    return int(math.ceil(math.log2(max(deg, 1)))) if deg > 1 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--degrees", default="2,4,8,16,32")
    ap.add_argument("--calib", type=int, default=256, help="examples for range calibration")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads((__import__("pathlib").Path(args.ckpt) / "classifier_meta.json").read_text())
    tok = C.get_tokenizer(meta["tokenizer"])

    # Build FHE (poly) classifier once; weights copied from the fine-tuned exact ckpt.
    lm = C.build_lm(args.ckpt, fhe=True, device=device, dtype=torch.float32).to(device).float()
    clf = C.MambaClassifier(lm).to(device).float()
    head_sd = torch.load(__import__("pathlib").Path(args.ckpt) / "head.pt", map_location=device)
    clf.head.load_state_dict(head_sd)
    clf.head.to(device=device, dtype=torch.float32)

    va_ids, va_len, va_lab = C.load_sst2(tok, "validation", meta["maxlen"])
    cal_ids, cal_len, cal_lab = C.load_sst2(tok, "validation", meta["maxlen"], limit=args.calib)

    # Restore true RMSNorm so the architecture matches real Mamba and activations stay bounded;
    # this isolates the nonlinearity-degree effect (the FHE path's affine-only norm diverges).
    install_real_rmsnorm()

    # 1) Calibrate nonlinearity input ranges with exact fns.
    rec = RangeRecorder()
    rec.install()
    with torch.no_grad():
        for bt, ln, lb in C.make_batches(cal_ids, cal_len, cal_lab, args.bs, tok.pad_token_id, False, device):
            clf(bt, ln)
    ranges = {k: (rec.lo[k], rec.hi[k]) for k in TORCH_FN}
    # exp(dt*A) has a pathological negative tail; exp(-30)~1e-13~0, so clamp the lower bound
    # (lossless) instead of wasting Chebyshev resolution over a ~[-2e5, hi] interval.
    ranges["exp"] = (max(ranges["exp"][0], -30.0), ranges["exp"][1])
    print("calibrated ranges (exp lower-clamped to -30):",
          {k: (round(v[0], 2), round(v[1], 2)) for k, v in ranges.items()}, flush=True)

    # exact-nonlinearity accuracy (sanity upper bound for this code path)
    acc_exact = C.evaluate(clf, va_ids, va_len, va_lab, args.bs, tok.pad_token_id, device)
    print(f"[exact-nonlinearity via FHE arch] acc={acc_exact:.4f}", flush=True)

    rows = []
    for deg in [int(d) for d in args.degrees.split(",")]:
        install_degree(deg, ranges, device)
        t0 = time.time()
        acc = C.evaluate(clf, va_ids, va_len, va_lab, args.bs, tok.pad_token_id, device)
        depth = ps_depth(deg)
        rows.append({"degree": deg, "acc": acc, "nonlin_depth": depth, "elapsed_s": round(time.time() - t0, 1)})
        print(f"degree={deg:>3}  acc={acc:.4f}  nonlin_mult_depth={depth}  ({rows[-1]['elapsed_s']}s)", flush=True)

    out = {
        "ckpt": args.ckpt,
        "n_val": len(va_lab),
        "calibrated_ranges": {k: list(v) for k, v in ranges.items()},
        "acc_exact_nonlinearity": acc_exact,
        "sweep": rows,
        "note": "Chebyshev approx over calibrated range with input clamping; nonlin_depth ~ ceil(log2 degree) per Paterson-Stockmeyer. exp() sits on the recurrent carry, so its depth is paid every timestep.",
    }
    print(json.dumps(out, indent=2), flush=True)
    if args.report_json:
        __import__("pathlib").Path(args.report_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
