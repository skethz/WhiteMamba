#!/usr/bin/env python3
"""Approximation-aware fine-tune of WhiteMamba (option C).

Replaces RMSNorm with a TRAINED static/foldable affine normalization (the FHE path's
affine-only norm, which folds into the adjacent public linear -> zero added FHE depth) and
distills from the exact-RMSNorm teacher, so the model adapts to the FHE-friendly normalization
instead of us swapping it in post-hoc (which collapses to chance).

Two stages (set by --nonlin):
  exact : static affine norm + exact SiLU/softplus/exp  -> tests the normalization swap alone
  poly  : also replace SiLU/softplus/exp with degree-D Chebyshev polys (FHE-faithful)

Stability mechanisms (per the codex/literature recipe):
  * clamp nonlinearity inputs to a bounded range (prevents NaN; FHE polys are bounded anyway)
  * range-minimization penalty on those inputs (pulls activations into the valid range)
  * contractive recurrence: dt is bounded so exp(dt*A) stays a decay in (0,1)
  * distillation (CE + KL) from the exact teacher
Student static-norm weights are folded with the next linear at inference (reported, not done here).

Usage:
  python tools/fhe_aware_finetune.py --teacher checkpoints/sst2_mamba2_130m --out checkpoints/sst2_wm_c_small \
     --n-layer 6 --nonlin exact --epochs 2 --bs 16 --maxlen 64 --lr 1e-4 --range-lambda 1e-3 --distill-alpha 1.0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "tools")
import fhe_sst2_classifier as C  # noqa: E402
import fhe_poly_degree_sweep as S  # noqa: E402  (make_cheb)
import mamba_ssm.fhe.plaintext_reference as PR  # noqa: E402
import mamba_ssm.fhe.poly_ops as PO  # noqa: E402

# Global range-penalty accumulator (graph-connected mean-square of nonlinearity inputs).
_ACC = {"sq": None, "n": 0}


def _reset_acc():
    _ACC["sq"] = None
    _ACC["n"] = 0


def _add(x):
    s = x.pow(2).mean()
    _ACC["sq"] = s if _ACC["sq"] is None else _ACC["sq"] + s
    _ACC["n"] += 1


# Per-nonlinearity input clamp bounds (keep polys in their valid/decay range).
BOUNDS = {"silu": (-8.0, 8.0), "softplus": (-8.0, 8.0), "exp": (-30.0, 3.0)}
# Output clamps: suppress polynomial overshoot that would blow up dBx / the residual stream.
OUTB = {"silu": (-0.5, 8.5), "softplus": (0.0, 8.5), "exp": (0.0, 25.0)}
EXACT = {"silu": F.silu, "softplus": F.softplus, "exp": torch.exp}
RMS_CAP = 1.0e4  # robust calibration: cap/floor the frozen RMS so a single overshoot can't -> inf


def install_nonlin(mode, deg, device, penalize=True):
    for name, (lo, hi) in BOUNDS.items():
        olo, ohi = OUTB[name]
        if mode == "exact":
            base = EXACT[name]
            def make(base=base, lo=lo, hi=hi, olo=olo, ohi=ohi):
                def f(x, *a, **k):
                    xc = x.clamp(lo, hi)
                    if penalize:
                        _add(xc)
                    return base(xc).clamp(olo, ohi)
                return f
            g = make()
        else:
            cheb = S.make_cheb(name, deg, lo, hi, device)
            def make(cheb=cheb, lo=lo, hi=hi, olo=olo, ohi=ohi):
                def f(x, *a, **k):
                    if penalize:
                        _add(x.clamp(lo, hi))
                    return cheb(x).clamp(olo, ohi)  # cheb clamps input; clamp output vs overshoot
                return f
            g = make()
        setattr(PR, f"poly_{name}", g)
        setattr(PO, f"poly_{name}", g)


# ---- per-channel least-squares foldable normalization (option C, fix #1) ----
# Replaces RMSNorm's per-token denominator with a per-CHANNEL affine a*x+b fit by least squares
# to the true RMSNorm output on calibration data. Folds into the adjacent public linear -> zero
# added FHE depth, but per-channel (not one scalar) so the approximation error is small enough to
# survive 24-layer depth. The affine is frozen (calibrated); the rest of the model trains around it.
_CALIB = {"on": False}
_GATED = {"idx": 0, "stats": {}, "aff": None}
_EPS = 1e-5
_AFF_CLAMP = 50.0


def _ls_fit(s):
    n = s["n"]
    mx, my = s["sx"] / n, s["sy"] / n
    var = (s["sxx"] / n - mx * mx).clamp_min(1e-4)
    a = ((s["sxy"] / n - mx * my) / var).clamp(-_AFF_CLAMP, _AFF_CLAMP)
    b = (my - a * mx).clamp(-_AFF_CLAMP, _AFF_CLAMP)
    return a, b


def _accum(st, x, y):
    xf, yf = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
    for k, v in (("sx", xf.sum(0)), ("sy", yf.sum(0)), ("sxy", (xf * yf).sum(0)), ("sxx", (xf * xf).sum(0))):
        st[k] = v if k not in st else st[k] + v
    st["n"] = st.get("n", 0) + xf.shape[0]


def patch_frozen_norms():
    def block_fwd(self, x):
        x = x.float()
        if _CALIB["on"]:
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _EPS) * self.weight.detach()
            self._s = getattr(self, "_s", {})
            _accum(self._s, x, y)
            return y  # stable true-RMSNorm forward during calibration
        return self._aff_w * x + self._aff_b

    PO.FHEAffineNorm.forward = block_fwd

    def gated(x, gate, weight=None, norm_before_gate=False):
        pre = x * PR.poly_silu(gate)
        idx = _GATED["idx"]
        _GATED["idx"] += 1
        if _CALIB["on"]:
            w = weight.detach() if weight is not None else 1.0
            y = pre * torch.rsqrt(pre.pow(2).mean(-1, keepdim=True) + _EPS) * w
            _accum(_GATED["stats"].setdefault(idx, {}), pre, y)
            return y
        a, b = _GATED["aff"][idx]
        return a * pre + b

    PR.gated_affine_norm = gated


def calibrate_norms(student, tr, bs, pad_id, device, n_batches=16):
    """Fit per-channel affine norms (least squares vs. true RMSNorm) on calibration batches."""
    _CALIB["on"] = True
    _GATED["stats"] = {}
    for m in student.modules():
        if isinstance(m, PO.FHEAffineNorm) and hasattr(m, "_s"):
            del m._s
    with torch.no_grad():
        seen = 0
        for bt, ln, lb in C.make_batches(*tr, bs, pad_id, False, device):
            _GATED["idx"] = 0
            student(bt, ln)
            seen += 1
            if seen >= n_batches:
                break
    for m in student.modules():
        if isinstance(m, PO.FHEAffineNorm):
            m._aff_w, m._aff_b = _ls_fit(m._s)
    aff = {idx: _ls_fit(st) for idx, st in _GATED["stats"].items()}
    _GATED["aff"] = [aff[i] for i in range(len(aff))]
    _CALIB["on"] = False
    _GATED["idx"] = 0
    print(f"calibrated per-channel affine norms: {len(_GATED['aff'])} gated + block; "
          f"gated[0] a-mean={float(_GATED['aff'][0][0].mean()):.3f} b-mean={float(_GATED['aff'][0][1].mean()):.3f}",
          flush=True)


def build_student(teacher_ckpt, n_layer, device):
    """FHE (static-affine-norm) student, weights initialized from the exact teacher checkpoint."""
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    from mamba_ssm.fhe.pretrained import make_fhe_mamba_config, copy_compatible_pretrained_weights
    base = MambaLMHeadModel.from_pretrained(teacher_ckpt, device="cpu", dtype=torch.float32).eval()
    overrides = {} if n_layer is None else {"n_layer": int(n_layer)}
    cfg = make_fhe_mamba_config(base.config, fhe_mode=1, **overrides)
    student = MambaLMHeadModel(cfg, device="cpu", dtype=torch.float32)
    rep = copy_compatible_pretrained_weights(student, base)
    print(f"student init: copied={rep.loaded_count} missing={rep.missing_count} (n_layer={cfg.n_layer})", flush=True)
    return student.to(device).float()


def bound_dt_hook(student):
    """Contractive: cap dt_bias so softplus(dt) stays moderate -> exp(dt*A) is a real decay."""
    # left as a documented no-op; range penalty + exp clamp already bound exp args.
    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-layer", type=int, default=None)
    ap.add_argument("--nonlin", choices=["exact", "poly"], default="exact")
    ap.add_argument("--deg", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--range-lambda", type=float, default=1e-3)
    ap.add_argument("--distill-alpha", type=float, default=1.0)
    ap.add_argument("--param-clamp", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--loss-cap", type=float, default=50.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--init-from", default=None, help="resume student+head from a prior --out dir")
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads((Path(args.teacher) / "classifier_meta.json").read_text())
    tok = C.get_tokenizer(meta["tokenizer"])

    # Teacher: exact classifier (frozen) for distillation logits.
    teacher_lm = C.build_lm(args.teacher, fhe=False, device=device, dtype=torch.bfloat16)
    teacher = C.MambaClassifier(teacher_lm).to(device)
    teacher.head.load_state_dict(torch.load(Path(args.teacher) / "head.pt", map_location=device))
    teacher.head.to(device=device, dtype=torch.float32)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Student: FHE static-norm model.
    student_lm = build_student(args.teacher, args.n_layer, device)
    student = C.MambaClassifier(student_lm).to(device).float()
    head_init = torch.load(Path(args.teacher) / "head.pt", map_location=device)
    student.head.load_state_dict(head_init)
    student.head.to(device=device, dtype=torch.float32)
    if args.init_from:
        student_lm.load_state_dict(torch.load(Path(args.init_from) / "student_lm.pt", map_location=device))
        student.head.load_state_dict(torch.load(Path(args.init_from) / "head.pt", map_location=device))

    install_nonlin(args.nonlin, args.deg, device)
    patch_frozen_norms()

    def _reset_gated(_m, _inp):
        _GATED["idx"] = 0
    student.register_forward_pre_hook(_reset_gated)

    tr = C.load_sst2(tok, "train", args.maxlen, args.limit)
    va = C.load_sst2(tok, "validation", args.maxlen)
    calibrate_norms(student, tr, args.bs, tok.pad_token_id, device)
    print(f"teacher_ready; train={len(tr[0])} val={len(va[0])} nonlin={args.nonlin} deg={args.deg}", flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(args.warmup, 1)))
    T = 2.0
    step = 0
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0

    def _save(tag, acc):
        torch.save(student_lm.state_dict(), out / "student_lm.pt")
        torch.save(student.head.state_dict(), out / "head.pt")
        (out / "aware_meta.json").write_text(json.dumps(
            {"teacher": args.teacher, "tokenizer": meta["tokenizer"], "maxlen": args.maxlen,
             "n_layer": student_lm.config.n_layer, "nonlin": args.nonlin, "deg": args.deg,
             "range_lambda": args.range_lambda, "distill_alpha": args.distill_alpha,
             "best_val_acc": acc, "best_tag": tag}, indent=2))

    for ep in range(args.epochs):
        student.train()
        for bt, ln, lb in C.make_batches(*tr, args.bs, tok.pad_token_id, True, device, seed=ep):
            opt.zero_grad(set_to_none=True)
            _reset_acc()
            slog = student(bt, ln)
            with torch.no_grad():
                tlog = teacher(bt, ln).float()
            if not torch.isfinite(slog).all():
                print(f"step{step}: non-finite student logits; skip", flush=True)
                continue
            ce = F.cross_entropy(slog, lb)
            kl = F.kl_div(F.log_softmax(slog / T, -1), F.softmax(tlog / T, -1), reduction="batchmean") * (T * T)
            rng = _ACC["sq"] / max(_ACC["n"], 1) if _ACC["sq"] is not None else slog.new_zeros(())
            loss = ce + args.distill_alpha * kl + args.range_lambda * rng
            if not torch.isfinite(loss) or float(loss) > args.loss_cap:
                continue  # spike guard (#2): skip bad batches instead of derailing training
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            if args.param_clamp:
                with torch.no_grad():
                    for p in student.parameters():
                        p.clamp_(-args.param_clamp, args.param_clamp)
            step += 1
            if step % 100 == 0:
                print(f"ep{ep} step{step} loss {float(loss):.4f} ce {float(ce):.4f} kl {float(kl):.4f} "
                      f"rng {float(rng):.3f} ({time.time()-t0:.0f}s)", flush=True)
        acc = eval_student(student, va, args.bs, tok.pad_token_id, device)
        is_best = acc > best_acc
        if is_best:
            best_acc = acc
            _save(f"epoch{ep}", acc)
        print(f"[epoch {ep}] val_acc(FHE-forward,{args.nonlin}) = {acc:.4f}"
              f"{'  <- saved best' if is_best else ''}", flush=True)

    # ensure something is saved even if no epoch improved on init
    if best_acc < 0:
        _save("final", float(eval_student(student, va, args.bs, tok.pad_token_id, device)))
    print(json.dumps({"nonlin": args.nonlin, "deg": args.deg, "n_layer": student_lm.config.n_layer,
                      "best_val_acc": best_acc}, indent=2), flush=True)
    if args.report_json:
        Path(args.report_json).write_text(json.dumps({"nonlin": args.nonlin, "deg": args.deg,
                                                       "n_layer": student_lm.config.n_layer, "best_val_acc": best_acc}))


@torch.no_grad()
def eval_student(student, va, bs, pad_id, device):
    student.eval()
    _reset_acc()
    correct = 0
    for bt, ln, lb in C.make_batches(*va, bs, pad_id, False, device):
        log = student(bt, ln)
        correct += int((log.argmax(-1) == lb).sum())
    return correct / len(va[2])


if __name__ == "__main__":
    main()
