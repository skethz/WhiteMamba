#!/usr/bin/env python
"""
NIAH ladder: canonical Mamba-2 at 130m / 370m / 780m / 1.3b.
Reuses the protocol from checkpoints/niah_run.py (same haystack, needle, cue,
depths, trials, success criterion, greedy-decode path).

Usage:
  python niah_orig_ladder.py [--sizes 130m,370m,780m,1.3b]

Writes: /scratch/hongse/FHE_LLM/fhe_mamba/checkpoints/niah_orig_ladder.json
"""
import os, sys, gc, json, time, random, glob, argparse

import torch

RESULTS_PATH = "/scratch/hongse/FHE_LLM/fhe_mamba/checkpoints/niah_orig_ladder.json"
WIKI_DIR = ("/scratch/hongse/FHE_LLM/hf_cache/hub/datasets--Salesforce--wikitext/"
            "snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1")
GEN_TOKENS  = 12
DEPTHS      = [0, 25, 50, 75, 100]
SEED        = 1234
LENGTHS     = [256, 512, 1024, 2048, 3072, 4096, 8192]
TRIALS      = 3

SIZES = ["130m", "370m", "780m", "1.3b"]
HF_IDS = {
    "130m": "state-spaces/mamba2-130m",
    "370m": "state-spaces/mamba2-370m",
    "780m": "state-spaces/mamba2-780m",
    "1.3b": "state-spaces/mamba2-1.3b",
}

def log(*a):
    print(*a, flush=True)

def load_haystack_text(min_chars=2_400_000):
    from datasets import load_dataset
    files = sorted(glob.glob(WIKI_DIR + "/train-*.parquet"))
    ds = load_dataset("parquet", data_files={"train": files}, split="train")
    parts, tot = [], 0
    for r in ds:
        t = r["text"]
        if t and len(t.strip()) > 200:
            parts.append(t.strip())
            tot += len(t)
            if tot >= min_chars:
                break
    text = "\n".join(parts)
    log(f"[haystack] {len(text):,} chars from {len(parts):,} wikitext-103 articles")
    return text

def rand_needle(rng):
    n = rng.randint(1_000_000, 9_999_999)
    return str(n), f"The special magic number is {n}."

def build_prompt(filler_ids, needle_ids, cue_ids, target_len, depth_pct, rng):
    n_needle = len(needle_ids)
    n_cue    = len(cue_ids)
    body_len = max(16, target_len - n_needle - n_cue)
    max_start = max(0, len(filler_ids) - body_len - 1)
    start = rng.randint(0, max_start) if max_start > 0 else 0
    body  = list(filler_ids[start : start + body_len])
    base_idx = int(round((depth_pct / 100.0) * body_len))
    jit  = int(round(0.03 * body_len))
    if jit > 0:
        base_idx += rng.randint(-jit, jit)
    base_idx = max(0, min(body_len, base_idx))
    return body[:base_idx] + list(needle_ids) + body[base_idx:] + list(cue_ids)

@torch.no_grad()
def mamba_greedy(model, input_ids, max_new):
    from mamba_ssm.utils.generation import InferenceParams
    B, L = input_ids.shape
    ip = InferenceParams(max_seqlen=L + max_new + 1, max_batch_size=B)
    out = model(input_ids, inference_params=ip, num_last_tokens=1)
    ip.seqlen_offset += L
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    gen = [nxt]
    for _ in range(max_new - 1):
        out = model(nxt, inference_params=ip, num_last_tokens=1)
        ip.seqlen_offset += 1
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        gen.append(nxt)
    return torch.cat(gen, dim=1)

def niah_grid(model, tok, filler_ids, cue_ids, tag):
    rng  = random.Random(SEED)
    device = "cuda"
    out  = {"lengths": LENGTHS, "depths": DEPTHS, "trials": TRIALS,
            "cells": {}, "mean_by_length": {}, "examples": []}
    n_ex = 0
    for L in LENGTHS:
        out["cells"][str(L)] = {}
        for d in DEPTHS:
            succ = 0
            lens_seen = []
            for t in range(TRIALS):
                n_str, needle_sent = rand_needle(rng)
                needle_ids = tok(" " + needle_sent)["input_ids"]
                ids = build_prompt(filler_ids, needle_ids, cue_ids, L, d, rng)
                lens_seen.append(len(ids))
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                t0  = time.time()
                gen = mamba_greedy(model, inp, GEN_TOKENS)
                gtxt = tok.decode(gen[0], skip_special_tokens=True)
                ok   = n_str in gtxt
                succ += int(ok)
                if n_ex < 12:
                    out["examples"].append({
                        "model": tag, "length": L, "depth": d, "trial": t,
                        "actual_tokens": len(ids), "N": n_str,
                        "gen": gtxt[:80], "success": bool(ok),
                        "sec": round(time.time() - t0, 2)})
                    n_ex += 1
            acc = succ / TRIALS
            out["cells"][str(L)][str(d)] = acc
            log(f"  [{tag}] len={L:>5} depth={d:>3}%  acc={acc:.2f}  "
                f"(tok~{int(sum(lens_seen)/len(lens_seen))})")
        m = sum(out["cells"][str(L)].values()) / len(DEPTHS)
        out["mean_by_length"][str(L)] = m
        log(f"  [{tag}] === len={L:>5}  MEAN acc={m:.3f} ===")
    eff80 = max([L for L in LENGTHS if out["mean_by_length"][str(L)] >= 0.8], default=None)
    eff50 = max([L for L in LENGTHS if out["mean_by_length"][str(L)] >= 0.5], default=None)
    out["effective_ctx_limit_0.8"] = eff80
    out["effective_ctx_limit_0.5"] = eff50
    log(f"  [{tag}] EFFECTIVE CTX (mean>=0.8): {eff80}   (mean>=0.5): {eff50}")
    return out

def run_size(size, haystack, results, tok):
    import mamba_ssm.modules.mamba2 as M2
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

    hf_id = HF_IDS[size]
    tag   = f"mamba2-{size}"
    log(f"\n{'='*70}\n[{tag}] loading {hf_id}\n{'='*70}")

    M2.causal_conv1d_fn     = None
    M2.causal_conv1d_update = None
    model = MambaLMHeadModel.from_pretrained(
        hf_id, device="cuda", dtype=torch.bfloat16).eval()
    for layer in model.backbone.layers:
        mx = layer.mixer
        if hasattr(mx, "use_mem_eff_path"):
            mx.use_mem_eff_path = False
        if hasattr(mx, "causal_conv1d_fn"):
            mx.causal_conv1d_fn = None
        if hasattr(mx, "causal_conv1d_update"):
            mx.causal_conv1d_update = None

    filler_ids = tok(haystack)["input_ids"]
    cue_ids    = tok("\nThe special magic number is")["input_ids"]
    log(f"  [{tag}] filler tokens: {len(filler_ids):,}  cue tokens: {len(cue_ids)}")

    t_start = time.time()
    grid = niah_grid(model, tok, filler_ids, cue_ids, tag)
    grid["elapsed_sec"] = round(time.time() - t_start, 1)
    results[tag] = grid
    save(results)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    log(f"  [{tag}] freed. cuda mem {torch.cuda.memory_allocated()/1e9:.2f} GB  "
        f"elapsed {grid['elapsed_sec']}s")

def save(results):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    log(f"[save] -> {RESULTS_PATH}")

def print_heatmap(tag, g):
    log("\n" + "#"*72)
    log(f"# HEATMAP  {tag}   (rows=length, cols=depth%)   [accuracy]")
    log("#"*72)
    hdr = "len \\ depth | " + " ".join(f"{d:>5}%" for d in g["depths"]) + " |  MEAN"
    log(hdr)
    log("-" * len(hdr))
    for L in g["lengths"]:
        row = " ".join(f"{g['cells'][str(L)][str(d)]:>5.2f} " for d in g["depths"])
        log(f"{L:>10} | {row}| {g['mean_by_length'][str(L)]:>5.3f}")
    log(f"  EFFECTIVE CTX (mean>=0.8): {g['effective_ctx_limit_0.8']}   "
        f"(mean>=0.5): {g['effective_ctx_limit_0.5']}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default=",".join(SIZES),
                    help="comma-separated subset, e.g. 130m,370m")
    args = ap.parse_args()
    sizes = [s.strip() for s in args.sizes.split(",")]

    random.seed(SEED)
    torch.manual_seed(SEED)
    log(f"torch {torch.__version__}  cuda_dev={os.environ.get('CUDA_VISIBLE_DEVICES')}  "
        f"n_dev={torch.cuda.device_count()}")
    log(f"Sizes to run: {sizes}")

    from transformers import AutoTokenizer
    log("Loading tokenizer EleutherAI/gpt-neox-20b ...")
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")

    haystack = load_haystack_text()

    results = {"meta": {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": "hope", "gpu": "CUDA_VISIBLE_DEVICES=1",
        "sizes": sizes,
        "haystack": "Salesforce/wikitext wikitext-103-raw-v1 train (offline parquet)",
        "needle": "The special magic number is {N}.  (N=random 7-digit int)",
        "cue": r"\nThe special magic number is",
        "gen_tokens": GEN_TOKENS, "trials": TRIALS,
        "depths_pct": DEPTHS, "lengths": LENGTHS, "seed": SEED,
        "success": "exact N substring in greedy generation",
        "causal_conv1d_disabled": True,
        "use_mem_eff_path": False,
    }}

    for sz in sizes:
        run_size(sz, haystack, results, tok)

    # Final summary heatmaps
    for sz in sizes:
        tag = f"mamba2-{sz}"
        if tag in results:
            print_heatmap(tag, results[tag])

    # Cross-size summary table
    log("\n" + "="*72)
    log("# CROSS-SIZE SUMMARY")
    log("="*72)
    log(f"{'size':>8} | {'eff_ctx(0.8)':>12} | {'eff_ctx(0.5)':>12} | " +
        " ".join(f"{L:>6}" for L in LENGTHS))
    log("-" * 90)
    for sz in sizes:
        tag = f"mamba2-{sz}"
        if tag not in results:
            continue
        g = results[tag]
        means = " ".join(f"{g['mean_by_length'][str(L)]:>6.3f}" for L in LENGTHS)
        log(f"{sz:>8} | {str(g['effective_ctx_limit_0.8']):>12} | "
            f"{str(g['effective_ctx_limit_0.5']):>12} | {means}")

    save(results)
    log("\nDONE.")

if __name__ == "__main__":
    main()
