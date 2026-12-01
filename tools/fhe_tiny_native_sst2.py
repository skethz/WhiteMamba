#!/usr/bin/env python3
"""Train a tiny FHE-NATIVE WhiteMamba SST-2 classifier from scratch; evaluate it under REAL CKKS.

The model is an FHEMamba2 stack whose *native* ops are already implemented by the existing
encrypted path (`forward_packed_encrypted`): degree-2 polynomial activations, affine norms,
plaintext weights, encrypted activations. Training FROM SCRATCH with these primitives means
there is NO approximation gap: the simulated forward and the encrypted forward compute the
same circuit, so a real-CKKS run of the *trained* classifier on real SST-2 inputs should match
to CKKS noise (~1e-11). This upgrades the "WhiteMamba runs under FHE" evidence from an
untrained toy to a trained model on real task inputs.

Classifier head = rows 0/1 of (untied) lm_head, so the packed encrypted hidden->logits path
with max_output_features=2 *is* the classifier.

  train:
    python tools/fhe_tiny_native_sst2.py train --out checkpoints/tiny_native_d8 \
        --d-model 8 --n-layer 1 --d-state 4 --headdim 4 --expand 2 --maxlen 12 --epochs 4
  evalenc (add --simulate for the fast plaintext-backend check):
    python tools/fhe_tiny_native_sst2.py evalenc --ckpt checkpoints/tiny_native_d8 \
        --n-examples 8 [--simulate] [--report-json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "tools")
import fhe_sst2_classifier as C  # noqa: E402  (tokenizer + SST-2 data utils)
import mamba_ssm.fhe.plaintext_reference as PR  # noqa: E402
from mamba_ssm.models.config_mamba import MambaConfig  # noqa: E402
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel  # noqa: E402
from mamba_ssm.fhe.ckks_backend import OpenFHECKKSBackend  # noqa: E402
from mamba_ssm.fhe.config import FHEConfig  # noqa: E402
from mamba_ssm.fhe.validation import estimate_packed_fhe_cost, validate_packed_encrypted_logits  # noqa: E402


def build_tiny(args, vocab_size):
    cfg = MambaConfig(
        d_model=args.d_model,
        d_intermediate=0,
        n_layer=args.n_layer,
        vocab_size=vocab_size,
        ssm_cfg={"layer": "Mamba2", "d_state": args.d_state, "headdim": args.headdim,
                 "expand": args.expand, "d_conv": args.d_conv},
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=False,
        tie_embeddings=False,
        fhe_cfg={"mode": 1},
    )
    return MambaLMHeadModel(cfg)


def class_logits(model, bt, lengths):
    out = model(bt).logits  # (B, L, Vpad)
    last = out[torch.arange(out.shape[0], device=out.device), lengths - 1]
    return last[:, :2]  # rows 0/1 of lm_head are the class logits


@torch.no_grad()
def sim_accuracy(model, ids_list, lengths, labels, bs, pad_id, device):
    model.eval()
    correct = 0
    for bt, ln, lb in C.make_batches(ids_list, lengths, labels, bs, pad_id, False, device):
        pred = class_logits(model, bt, ln).argmax(-1)
        correct += int((pred == lb).sum())
    return correct / len(labels)


def cmd_train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Train on the EXACT encrypted circuit (no contractive clamp) when --no-clamp is set,
    # so sim==encrypted by construction; the model must learn clamp-free-stable dynamics.
    PR.CONTRACTIVE_CLAMP = not args.no_clamp
    tok = C.get_tokenizer("state-spaces/mamba2-130m")
    tr = C.load_sst2(tok, "train", args.maxlen, args.limit)
    va = C.load_sst2(tok, "validation", args.maxlen)
    model = build_tiny(args, len(tok)).to(device).float()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"tiny native FHEMamba2: d_model={args.d_model} n_layer={args.n_layer} "
          f"d_state={args.d_state} headdim={args.headdim} params={n_params/1e6:.2f}M device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    best = -1.0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step = 0
    for ep in range(args.epochs):
        model.train()
        for bt, ln, lb in C.make_batches(*tr, args.bs, tok.pad_token_id, True, device, seed=ep):
            opt.zero_grad(set_to_none=True)
            logits = class_logits(model, bt, ln)
            loss = F.cross_entropy(logits, lb)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if args.param_clamp:
                with torch.no_grad():
                    for p in model.parameters():
                        p.clamp_(-args.param_clamp, args.param_clamp)
            step += 1
            if step % 200 == 0:
                print(f"ep{ep} step{step} loss {float(loss):.4f} ({time.time()-t0:.0f}s)", flush=True)
        acc = sim_accuracy(model, *va, args.bs, tok.pad_token_id, device)
        mark = acc > best
        if mark:
            best = acc
            model.save_pretrained(out)
        print(f"[epoch {ep}] val_acc(sim, clamp on) = {acc:.4f}{'  <- saved best' if mark else ''}", flush=True)

    # Equivalence check: encrypted path has NO contractive clamp; evaluate with clamp off.
    trained_with_clamp = PR.CONTRACTIVE_CLAMP
    PR.CONTRACTIVE_CLAMP = False
    acc_off = sim_accuracy(model, *va, args.bs, tok.pad_token_id, device)
    PR.CONTRACTIVE_CLAMP = trained_with_clamp
    equiv = (not trained_with_clamp) or abs(acc_off - best) < 1e-9
    print(f"[final] val_acc clamp_off = {acc_off:.4f} (best during training {best:.4f}); "
          f"{'EXACT-equivalent to encrypted circuit' if equiv else 'clamp ACTIVE somewhere - check'}",
          flush=True)
    meta = {"maxlen": args.maxlen, "best_val_acc": best, "val_acc_clamp_off": acc_off,
            "trained_with_clamp": trained_with_clamp,
            "d_model": args.d_model, "n_layer": args.n_layer, "d_state": args.d_state,
            "headdim": args.headdim, "expand": args.expand}
    (out / "tiny_native_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


def cmd_evalenc(args):
    meta = json.loads((Path(args.ckpt) / "tiny_native_meta.json").read_text())
    tok = C.get_tokenizer("state-spaces/mamba2-130m")
    model = MambaLMHeadModel.from_pretrained(args.ckpt, device="cpu").double().eval()
    PR.CONTRACTIVE_CLAMP = False  # match the encrypted circuit exactly
    va_ids, va_len, va_lab = C.load_sst2(tok, "validation", meta["maxlen"])

    backend = OpenFHECKKSBackend(FHEConfig(
        enabled=True, scale_bits=args.scale_bits,
        multiplicative_depth_budget=args.depth, slot_count=args.slot_count,
        simulate_when_openfhe_missing=args.simulate, force_simulation=args.simulate,
    ))
    # Select eval examples: optionally cap token length (CKKS depth/precision grows with seqlen)
    # and run shortest-first so results land early. Real validation sentences either way.
    order = list(range(len(va_lab)))
    if args.max_seqlen:
        order = [i for i in order if len(va_ids[i]) <= args.max_seqlen]
    if args.sort_by_length:
        order.sort(key=lambda i: len(va_ids[i]))
    order = order[: args.n_examples]
    print(f"selected examples {order} (lengths {[len(va_ids[i]) for i in order]})", flush=True)

    rows = []
    n = len(order)
    for i in order:
        ids = torch.tensor([va_ids[i]], dtype=torch.long)
        cost = estimate_packed_fhe_cost(model, ids, num_last_tokens=1, max_output_features=2)
        res = validate_packed_encrypted_logits(
            model, ids, backend, num_last_tokens=1, max_output_features=2,
            rtol=args.rtol, atol=args.atol, top_k=1,
        )
        enc_pred = int(res.top_indices[0])
        with torch.no_grad():
            sim_pred = int(model(ids, num_last_tokens=1).logits[0, -1, :2].argmax())
        row = {"i": i, "seqlen": int(ids.shape[1]), "label": int(va_lab[i]),
               "sim_pred": sim_pred, "enc_pred": enc_pred,
               "match": enc_pred == sim_pred, "correct": enc_pred == int(va_lab[i]),
               "max_abs_err": res.max_abs_error, "elapsed_s": round(res.elapsed_seconds, 1),
               "state_terms": cost.recurrence_state_terms, "passed": res.passed,
               "simulated": res.simulated}
        rows.append(row)
        print(json.dumps(row), flush=True)

    summary = {
        "ckpt": args.ckpt, "n": n,
        "simulated_backend": bool(args.simulate),
        "enc_eq_sim": sum(r["match"] for r in rows) / n,
        "enc_accuracy": sum(r["correct"] for r in rows) / n,
        "sim_val_acc_full": meta.get("val_acc_clamp_off"),
        "max_abs_err_overall": max(r["max_abs_err"] for r in rows),
        "total_encrypted_seconds": round(sum(r["elapsed_s"] for r in rows), 1),
        "all_passed": all(r["passed"] for r in rows),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.report_json:
        Path(args.report_json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--out", required=True)
    pt.add_argument("--d-model", type=int, default=8)
    pt.add_argument("--n-layer", type=int, default=1)
    pt.add_argument("--d-state", type=int, default=4)
    pt.add_argument("--headdim", type=int, default=4)
    pt.add_argument("--expand", type=int, default=2)
    pt.add_argument("--d-conv", type=int, default=4)
    pt.add_argument("--maxlen", type=int, default=12)
    pt.add_argument("--epochs", type=int, default=4)
    pt.add_argument("--bs", type=int, default=64)
    pt.add_argument("--lr", type=float, default=2e-3)
    pt.add_argument("--param-clamp", type=float, default=None)
    pt.add_argument("--no-clamp", action="store_true",
                    help="train on the exact encrypted circuit (no contractive dA clamp)")
    pt.add_argument("--limit", type=int, default=None)
    pt.set_defaults(func=cmd_train)
    pe = sub.add_parser("evalenc")
    pe.add_argument("--ckpt", required=True)
    pe.add_argument("--n-examples", type=int, default=8)
    pe.add_argument("--max-seqlen", type=int, default=None)
    pe.add_argument("--sort-by-length", action="store_true")
    pe.add_argument("--simulate", action="store_true")
    pe.add_argument("--scale-bits", type=int, default=45)
    pe.add_argument("--depth", type=int, default=30)
    pe.add_argument("--slot-count", type=int, default=32)
    pe.add_argument("--rtol", type=float, default=5e-2)
    pe.add_argument("--atol", type=float, default=5e-2)
    pe.add_argument("--report-json", default=None)
    pe.set_defaults(func=cmd_evalenc)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
