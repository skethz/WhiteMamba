"""Approximation-aware LM-corpus conversion of WhiteMamba (option C, on Mamba's data distribution).

Continual-trains the FHE-faithful model (per-channel foldable norm + polynomial nonlinearities +
contractive decay) on Pile text with next-token LM loss + KL distillation from the exact Mamba teacher
+ range-minimization, so it relearns general language modeling under the FHE-friendly approximations.
This is what gives a *competitive* number on the published LM benchmarks (vs. the post-hoc collapse).

Data: NeelNanda/pile-10k (a Pile sample, same distribution as Mamba's training Pile) by default;
use monology/pile-uncopyrighted (streaming) for scale-up. Tokenizer: GPT-NeoX-20B (Mamba's).

  python tools/fhe_lm_convert.py --out checkpoints/wm_lm_convert --steps 800 --seqlen 128 --bs 4 \
      --nonlin poly --deg 5 --lr 3e-5 --eval-every 200
"""
import argparse
import json
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "tools")
import fhe_aware_finetune as AW  # noqa: E402  (install_nonlin, patch_frozen_norms, _ls_fit, _ACC, _GATED, PO)
import mamba_ssm.fhe.plaintext_reference as PRR  # noqa: E402
import mamba_ssm.modules.mamba2 as M2  # noqa: E402
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel  # noqa: E402
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config, copy_compatible_pretrained_weights  # noqa: E402


def get_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_chunks(tok, seqlen, dataset, n_docs, hold_docs, streaming=False):
    """Tokenize a Pile sample into fixed seqlen chunks; return (train_chunks, val_chunks)."""
    from datasets import load_dataset
    if streaming:  # e.g. monology/pile-uncopyrighted: take n_docs from the stream (fresh data)
        it = iter(load_dataset(dataset, split="train", streaming=True))
        texts = []
        for ex in it:
            t = ex.get("text", "")
            if t.strip():
                texts.append(t)
            if len(texts) >= n_docs:
                break
    else:
        ds = load_dataset(dataset, split="train")
        texts = ds["text"]
    n_docs = min(n_docs, len(texts))
    eos = tok.eos_token_id

    def pack(doc_range):
        buf, out = [], []
        for i in doc_range:
            buf.extend(tok(texts[i])["input_ids"]); buf.append(eos)
            while len(buf) >= seqlen:
                out.append(buf[:seqlen]); buf = buf[seqlen:]
        return out

    train = pack(range(0, n_docs - hold_docs))
    val = pack(range(n_docs - hold_docs, n_docs))
    return train, val


def build_teacher(device):
    M2.causal_conv1d_fn = None
    M2.causal_conv1d_update = None
    t = MambaLMHeadModel.from_pretrained("state-spaces/mamba2-130m", device=device, dtype=torch.bfloat16).eval()
    for layer in t.backbone.layers:
        if hasattr(layer.mixer, "use_mem_eff_path"):
            layer.mixer.use_mem_eff_path = False
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def build_student(device, n_layer):
    base = MambaLMHeadModel.from_pretrained("state-spaces/mamba2-130m", device="cpu", dtype=torch.float32).eval()
    overrides = {} if n_layer is None else {"n_layer": int(n_layer)}
    cfg = make_fhe_mamba_config(base.config, fhe_mode=1, **overrides)
    s = MambaLMHeadModel(cfg, device="cpu", dtype=torch.float32)
    copy_compatible_pretrained_weights(s, base)
    return s.to(device).float()


def lm_calibrate(student, chunks, device, n=16):
    AW._CALIB["on"] = True
    AW._GATED["stats"] = {}
    for m in student.modules():
        if isinstance(m, AW.PO.FHEAffineNorm) and hasattr(m, "_s"):
            del m._s
    with torch.no_grad():
        for c in chunks[:n]:
            AW._GATED["idx"] = 0
            student(torch.tensor([c], device=device))
    for m in student.modules():
        if isinstance(m, AW.PO.FHEAffineNorm):
            m._aff_w, m._aff_b = AW._ls_fit(m._s)
    aff = {idx: AW._ls_fit(st) for idx, st in AW._GATED["stats"].items()}
    AW._GATED["aff"] = [aff[i] for i in range(len(aff))]
    AW._CALIB["on"] = False
    AW._GATED["idx"] = 0


# Per-layer residual-stream taps for deep supervision (gradient at every block, so saturated
# deep paths don't leave early layers unaligned).
S_TAPS, T_TAPS = {}, {}


def attach_taps(model, store):
    for i, blk in enumerate(model.backbone.layers):
        def mk(idx):
            def hook(mod, inp, out):
                h, r = out if isinstance(out, tuple) else (out, None)
                store[idx] = h if r is None else h + r
            return hook
        blk.register_forward_hook(mk(i))


def make_norms_trainable(student):
    """Foldable-norm affines become parameters so each layer can repair calibration mis-scale.
    Still fold-able at inference (constants after training)."""
    for m in student.modules():
        if isinstance(m, AW.PO.FHEAffineNorm):
            m._aff_w = nn.Parameter(m._aff_w.detach())
            m._aff_b = nn.Parameter(m._aff_b.detach())
    ga = nn.ParameterList([nn.Parameter(a.detach()) for a, b in AW._GATED["aff"]])
    gb = nn.ParameterList([nn.Parameter(b.detach()) for a, b in AW._GATED["aff"]])
    student.gated_aff_a, student.gated_aff_b = ga, gb
    AW._GATED["aff"] = [(ga[i], gb[i]) for i in range(len(ga))]


def batches(chunks, bs, device, shuffle, seed=0):
    idx = list(range(len(chunks)))
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(chunks), generator=g).tolist()
    for i in range(0, len(idx) - bs + 1, bs):
        rows = [chunks[j] for j in idx[i:i + bs]]
        yield torch.tensor(rows, dtype=torch.long, device=device)


@torch.no_grad()
def val_ppl(student, val_chunks, bs, device, max_batches=20):
    student.eval()
    tot, ntok = 0.0, 0
    for bi, ids in enumerate(batches(val_chunks, bs, device, False)):
        AW._GATED["idx"] = 0
        logits = student(ids).logits.float()
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                             ids[:, 1:].reshape(-1), reduction="sum")
        tot += float(ce); ntok += ids[:, 1:].numel()
        if bi + 1 >= max_batches:
            break
    return math.exp(min(tot / max(ntok, 1), 50.0))  # cap to avoid overflow in reporting


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="NeelNanda/pile-10k")
    ap.add_argument("--streaming", action="store_true")
    ap.add_argument("--n-docs", type=int, default=4000)
    ap.add_argument("--hold-docs", type=int, default=100)
    ap.add_argument("--seqlen", type=int, default=128)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--nonlin", choices=["exact", "poly"], default="poly")
    ap.add_argument("--deg", type=int, default=5)
    ap.add_argument("--range-lambda", type=float, default=5e-3)
    ap.add_argument("--distill-alpha", type=float, default=1.0)
    ap.add_argument("--feat-alpha", type=float, default=0.0,
                    help="weight of RMS-normalized hidden-state MSE vs teacher (works even when logits diverge)")
    ap.add_argument("--ce-gate", type=float, default=1e9,
                    help="apply CE/KL only when CE is below this (diverged logits give useless gradients)")
    ap.add_argument("--loss-cap", type=float, default=50.0)
    ap.add_argument("--n-layer", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--calib-chunks", type=int, default=16)
    ap.add_argument("--init-from", default=None, help="resume student from a prior conversion out dir")
    ap.add_argument("--clamp-bound", type=float, default=16.0,
                    help="SiLU/softplus clamp half-width; tighter (e.g. 8) makes low-degree polys accurate")
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Chunked (SSD-style) FHE-faithful scan: identical circuit, ~10x faster -> LM-scale feasible.
    PRR.CHUNKED_SCAN = True
    tok = get_tokenizer()
    train_chunks, val_chunks = load_chunks(tok, args.seqlen, args.dataset, args.n_docs, args.hold_docs,
                                           streaming=args.streaming)
    print(f"train_chunks={len(train_chunks)} val_chunks={len(val_chunks)} seqlen={args.seqlen}", flush=True)

    student = build_student(device, args.n_layer)
    teacher = build_teacher(device)
    # Stage-A clamps widened to +/-16: hard clamps have zero gradient when saturated, which
    # killed learning at +/-8 (rng ~45 => widespread saturation). Range penalty pulls inward.
    cb = args.clamp_bound
    AW.BOUNDS["silu"] = (-cb, cb)
    AW.OUTB["silu"] = (-0.5, cb)
    AW.BOUNDS["softplus"] = (-cb, cb)
    AW.OUTB["softplus"] = (0.0, cb)
    AW.install_nonlin(args.nonlin, args.deg, device, penalize=True)
    AW.patch_frozen_norms()
    student.register_forward_pre_hook(lambda m, i: AW._GATED.__setitem__("idx", 0))
    attach_taps(student, S_TAPS)
    attach_taps(teacher, T_TAPS)
    lm_calibrate(student, train_chunks, device, n=args.calib_chunks)
    make_norms_trainable(student)
    if args.init_from:
        from pathlib import Path as _P
        student.load_state_dict(torch.load(_P(args.init_from) / "student_lm.pt", map_location=device))
        print(f"resumed student from {args.init_from}", flush=True)
    base_ppl = val_ppl(student, val_chunks, args.bs, device)
    print(f"[post-calib, pre-train] val_ppl(capped)={base_ppl:.2f}", flush=True)

    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)

    def _lr(s):  # linear warmup then cosine decay to 10% (c4 destabilized late at constant lr)
        if s < args.warmup:
            return (s + 1) / max(args.warmup, 1)
        frac = (s - args.warmup) / max(args.steps - args.warmup, 1)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * min(frac, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr)
    T = 2.0
    best_ppl = float("inf")
    step = 0
    it = 0
    skip_nf = 0
    skip_cap = 0
    last_bad = ""
    max_it = args.steps * 8  # safety bound if many batches skip
    t0 = time.time()
    data = batches(train_chunks, args.bs, device, True)
    while step < args.steps and it < max_it:
        it += 1
        if it % 200 == 0:
            print(f"[it {it}] step={step} skip_nonfinite={skip_nf} skip_cap={skip_cap} "
                  f"last_bad={last_bad} ({time.time()-t0:.0f}s)", flush=True)
        try:
            ids = next(data)
        except StopIteration:
            data = batches(train_chunks, args.bs, device, True, seed=step)
            ids = next(data)
        student.train()
        opt.zero_grad(set_to_none=True)
        AW._ACC["sq"] = None; AW._ACC["n"] = 0
        AW._GATED["idx"] = 0
        hs = student.backbone(ids)  # idx reset above; hidden states for feature distillation
        slog = student.lm_head(hs)
        if not torch.isfinite(slog).all():
            skip_nf += 1
            last_bad = "nonfinite_logits"
            continue  # do NOT advance step on a skipped batch (keeps eval schedule reliable)
        ce = F.cross_entropy(slog[:, :-1].reshape(-1, slog.shape[-1]), ids[:, 1:].reshape(-1))
        ce_ok = bool(float(ce) < args.ce_gate)
        need_teacher = args.feat_alpha > 0 or (args.distill_alpha > 0 and ce_ok)
        if need_teacher:
            with torch.no_grad():
                ths = teacher.backbone(ids).float()
                tlog = teacher.lm_head(ths.to(next(teacher.parameters()).dtype)).float()
        if args.feat_alpha > 0:
            def _nrm(t, detach_scale):
                s = (t.detach() if detach_scale else t).pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                return t / s
            terms = [F.mse_loss(_nrm(hs, True), _nrm(ths, False))]
            for i in sorted(S_TAPS):  # deep supervision at every block
                if i in T_TAPS:
                    terms.append(F.mse_loss(_nrm(S_TAPS[i], True), _nrm(T_TAPS[i].float(), False)))
            feat = torch.stack(terms).mean()
        else:
            feat = slog.new_zeros(())
        if args.distill_alpha > 0 and ce_ok:
            kl = F.kl_div(F.log_softmax(slog[:, :-1] / T, -1), F.softmax(tlog[:, :-1] / T, -1),
                          reduction="batchmean") * (T * T)
        else:
            kl = slog.new_zeros(())
        rng = AW._ACC["sq"] / max(AW._ACC["n"], 1) if AW._ACC["sq"] is not None else slog.new_zeros(())
        loss = args.feat_alpha * feat + (ce + args.distill_alpha * kl if ce_ok else 0.0 * ce) \
            + args.range_lambda * rng
        if not torch.isfinite(loss) or float(loss) > args.loss_cap:
            skip_cap += 1
            last_bad = f"loss={float(loss):.3g}(ce={float(ce):.3g},kl={float(kl):.3g},rng={float(rng):.3g})"
            continue  # skip spike; do NOT advance step
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step(); sched.step()
        step += 1
        if step % 50 == 0:
            print(f"step{step} loss {float(loss):.3f} feat {float(feat):.4f} ce {float(ce):.3g}"
                  f"{'' if ce_ok else '(gated)'} kl {float(kl):.3f} rng {float(rng):.2f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ppl = val_ppl(student, val_chunks, args.bs, device)
            best = ppl < best_ppl
            if best:
                best_ppl = ppl
                torch.save(student.state_dict(), out / "student_lm.pt")
                (out / "convert_meta.json").write_text(json.dumps(
                    {"dataset": args.dataset, "seqlen": args.seqlen, "nonlin": args.nonlin, "deg": args.deg,
                     "clamp_bound": args.clamp_bound,
                     "n_layer": student.config.n_layer, "step": step, "best_val_ppl": best_ppl}, indent=2))
            print(f"[step {step}] val_ppl={ppl:.3f}{'  <- saved best' if best else ''}", flush=True)

    print(json.dumps({"nonlin": args.nonlin, "deg": args.deg, "best_val_ppl": best_ppl,
                      "pre_train_val_ppl_capped": base_ppl}, indent=2), flush=True)
    if args.report_json:
        Path(args.report_json).write_text(json.dumps({"best_val_ppl": best_ppl, "nonlin": args.nonlin, "deg": args.deg}))


if __name__ == "__main__":
    main()
