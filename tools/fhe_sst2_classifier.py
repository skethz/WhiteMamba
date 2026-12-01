#!/usr/bin/env python3
"""SST-2 classification with a Mamba2 backbone, for the WhiteMamba FHE evaluation.

Produces the exact -> poly accuracy columns:
  * exact: real Mamba2 (Triton scan, exact nonlinearities)
  * poly : FHEMamba2 (degree-2 polynomial SiLU/softplus/exp), same weights

Subcommands:
  train --backbone state-spaces/mamba2-130m --out DIR [--epochs 2 --bs 16 --maxlen 64 --lr 2e-5]
  eval  --ckpt DIR --mode {exact,poly} [--limit N]

A last-real-token linear head on top of the (norm_f-normalized) backbone hidden states.
The real Mamba2 fast/fused CUDA conv is disabled (causal_conv1d build mismatch); we fall
back to torch conv + Triton ssd scan, which is exact and fast on GPU.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def patch_exact_mamba2():
    """Disable the fused causal_conv1d path so exact Mamba2 runs on torch conv + Triton scan."""
    import mamba_ssm.modules.mamba2 as m2
    m2.causal_conv1d_fn = None
    m2.causal_conv1d_update = None


def get_tokenizer(name):
    from transformers import AutoTokenizer
    for cand in (name, "EleutherAI/gpt-neox-20b"):
        try:
            tok = AutoTokenizer.from_pretrained(cand)
            break
        except Exception:
            tok = None
    if tok is None:
        raise RuntimeError("could not load a tokenizer")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_sst2(tokenizer, split, maxlen, limit=None):
    from datasets import load_dataset
    ds = load_dataset("glue", "sst2", split=split)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    sents = [str(s) for s in ds["sentence"]]
    labels = torch.tensor([int(x) for x in ds["label"]], dtype=torch.long)
    enc = tokenizer(sents, truncation=True, max_length=maxlen)
    ids_list = enc["input_ids"]
    lengths = torch.tensor([len(x) for x in ids_list], dtype=torch.long)
    return ids_list, lengths, labels


def make_batches(ids_list, lengths, labels, bs, pad_id, shuffle, device, seed=0):
    n = len(ids_list)
    order = list(range(n))
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        order = torch.randperm(n, generator=g).tolist()
    for i in range(0, n, bs):
        idx = order[i : i + bs]
        L = max(int(lengths[j]) for j in idx)
        bt = torch.full((len(idx), L), pad_id, dtype=torch.long)
        for r, j in enumerate(idx):
            row = ids_list[j]
            bt[r, : len(row)] = torch.tensor(row, dtype=torch.long)
        yield (
            bt.to(device),
            lengths[idx].to(device),
            labels[idx].to(device),
        )


class MambaClassifier(nn.Module):
    def __init__(self, lm_model, num_labels=2):
        super().__init__()
        self.backbone = lm_model.backbone
        self.config = lm_model.config
        self.head = nn.Linear(int(lm_model.config.d_model), num_labels)

    def forward(self, input_ids, lengths):
        h = self.backbone(input_ids)  # (B, L, d), norm_f applied
        last = h[torch.arange(h.shape[0], device=h.device), lengths - 1]  # (B, d)
        return self.head(last.float())


def build_lm(backbone_id, fhe, device, dtype):
    import torch as _t
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    if not fhe:
        patch_exact_mamba2()
        model = MambaLMHeadModel.from_pretrained(backbone_id, device=device, dtype=dtype).eval()
        for layer in model.backbone.layers:
            if hasattr(layer.mixer, "use_mem_eff_path"):
                layer.mixer.use_mem_eff_path = False
        return model
    # FHE (poly) backbone with identical config, weights copied later
    from mamba_ssm.models.config_mamba import MambaConfig
    from mamba_ssm.fhe.pretrained import make_fhe_mamba_config
    base = MambaLMHeadModel.from_pretrained(backbone_id, device="cpu", dtype=_t.float32).eval()
    cfg = make_fhe_mamba_config(base.config, fhe_mode=1)
    fhe_model = MambaLMHeadModel(cfg, device="cpu", dtype=_t.float32).eval()
    from mamba_ssm.fhe.pretrained import copy_compatible_pretrained_weights
    copy_compatible_pretrained_weights(fhe_model, base)
    return fhe_model


@torch.no_grad()
def evaluate(clf, ids_list, lengths, labels, bs, pad_id, device):
    clf.eval()
    correct = 0
    for bt, ln, lb in make_batches(ids_list, lengths, labels, bs, pad_id, False, device):
        logits = clf(bt, ln)
        correct += int((logits.argmax(-1) == lb).sum())
    return correct / len(labels)


def cmd_train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = get_tokenizer(args.backbone)
    lm = build_lm(args.backbone, fhe=False, device=device, dtype=dtype)
    clf = MambaClassifier(lm).to(device)
    clf.head.to(device=device, dtype=torch.float32)

    tr_ids, tr_len, tr_lab = load_sst2(tok, "train", args.maxlen, args.limit)
    va_ids, va_len, va_lab = load_sst2(tok, "validation", args.maxlen)
    print(f"train={len(tr_ids)} val={len(va_ids)} device={device}", flush=True)

    opt = torch.optim.AdamW(clf.parameters(), lr=args.lr, weight_decay=0.01)
    step = 0
    t0 = time.time()
    for ep in range(args.epochs):
        clf.train()
        for bt, ln, lb in make_batches(tr_ids, tr_len, tr_lab, args.bs, tok.pad_token_id, True, device, seed=ep):
            opt.zero_grad(set_to_none=True)
            logits = clf(bt, ln)
            loss = F.cross_entropy(logits, lb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 200 == 0:
                print(f"ep{ep} step{step} loss {float(loss):.4f} ({time.time()-t0:.0f}s)", flush=True)
        acc = evaluate(clf, va_ids, va_len, va_lab, args.bs, tok.pad_token_id, device)
        print(f"[epoch {ep}] val_acc(exact) = {acc:.4f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lm.save_pretrained(out)  # backbone+lm_head config & weights (fine-tuned)
    torch.save(clf.head.state_dict(), out / "head.pt")
    meta = {"backbone": args.backbone, "tokenizer": args.backbone, "maxlen": args.maxlen,
            "epochs": args.epochs, "bs": args.bs, "lr": args.lr, "num_labels": 2}
    (out / "classifier_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved classifier to {out}", flush=True)


def cmd_eval(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads((Path(args.ckpt) / "classifier_meta.json").read_text())
    tok = get_tokenizer(meta["tokenizer"])
    fhe = args.mode == "poly"
    dtype = torch.float32 if fhe else (torch.bfloat16 if device == "cuda" else torch.float32)
    lm = build_lm(args.ckpt, fhe=fhe, device=device, dtype=dtype)
    if fhe:
        lm = lm.to(device).float()
    clf = MambaClassifier(lm).to(device)
    if fhe:
        clf = clf.float()
    head_sd = torch.load(Path(args.ckpt) / "head.pt", map_location=device)
    clf.head.load_state_dict(head_sd)
    clf.head.to(device=device, dtype=torch.float32)

    va_ids, va_len, va_lab = load_sst2(tok, "validation", meta["maxlen"], args.limit)
    t0 = time.time()
    acc = evaluate(clf, va_ids, va_len, va_lab, args.bs, tok.pad_token_id, device)
    print(json.dumps({"mode": args.mode, "n": len(va_lab), "val_acc": acc,
                      "elapsed_s": round(time.time() - t0, 1)}, indent=2), flush=True)
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(
            {"mode": args.mode, "n": len(va_lab), "val_acc": acc}, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--backbone", default="state-spaces/mamba2-130m")
    pt.add_argument("--out", required=True)
    pt.add_argument("--epochs", type=int, default=2)
    pt.add_argument("--bs", type=int, default=16)
    pt.add_argument("--maxlen", type=int, default=64)
    pt.add_argument("--lr", type=float, default=2e-5)
    pt.add_argument("--limit", type=int, default=None)
    pt.set_defaults(func=cmd_train)
    pe = sub.add_parser("eval")
    pe.add_argument("--ckpt", required=True)
    pe.add_argument("--mode", choices=["exact", "poly"], required=True)
    pe.add_argument("--bs", type=int, default=32)
    pe.add_argument("--limit", type=int, default=None)
    pe.add_argument("--report-json", default=None)
    pe.set_defaults(func=cmd_eval)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
