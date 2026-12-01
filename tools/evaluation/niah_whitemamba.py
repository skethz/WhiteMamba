#!/usr/bin/env python
"""
Needle-in-a-Haystack (NIAH) for WhiteMamba Circuit C at mamba2-2.7b (PLAINTEXT, MEASURE-ONLY).

Compares the FHE-arch circuit (Circuit C, per-site rsqrt RMSNorm + deg-48 nonlins + bounded
decay) against the SAME FHE forward with EXACT rsqrt (mode=exact = "Original" under the identical
forward), at the same length x depth grid, to locate WhiteMamba's retrieval limit relative to the
canonical mamba2-2.7b (perfect <=1024, 0.93 @ 2048/3072, 0.00 @ 4096 -> limit 3072).

Protocol = identical to checkpoints/niah_run.py (completion-style):
  haystack = wikitext-103 filler; needle "The special magic number is {N}." (N rand 7-digit int);
  insert at depth d; cue "\nThe special magic number is"; greedy-decode GEN_TOKENS; success = exact
  N substring. tok = EleutherAI/gpt-neox-20b (same as mamba2-2.7b).

Circuit C = tools/persite_rsqrt_C.py build_C but with mamba2-2.7b ORIGINAL weights (no retrain):
  deg-48 cheby SiLU/softplus (+/-16), bounded decay exp[-30,0.5], A_MAX=16, per-site rsqrt RMSNorm
  (poly seed + Newton incl. g0 deg-21-seed + Newton). Two rsqrt modes at the SAME grid:
    exact   = torch.rsqrt (the FHE forward with exact normalization; "Original-same-forward")
    persite = Circuit C (per-site polynomial rsqrt; "WhiteMamba")

DECODE NOTE: the FHE arch (FHEMamba2.forward) ignores inference_params -> there is no stateful
single-token step. Greedy decode therefore re-runs the FULL prefix per new token (full-prefill
generation). build_C registers a forward_pre_hook that resets the gated-site counter each forward,
so repeated full forwards keep per-site norms correct.

FAILURE-MODE DIAGNOSIS: per cell we record (a) whether any cue-position logit was non-finite
(NaN/Inf -> out-of-band / saturation divergence), (b) the max out-of-range rate across rsqrt sites
on the prefix (persite mode), and (c) the max |hidden| at the final layer. This distinguishes
WhiteMamba's expected out-of-band-NaN divergence from the original's coherent recurrent cliff
(finite logits, wrong-but-in-distribution token).
"""
import os, sys, gc, json, time, random, glob, argparse, math

import torch

sys.path.insert(0, "tools")
import fhe_lm_convert as LC
import fhe_aware_finetune as AW
import mamba_ssm.fhe.plaintext_reference as PRR
import persite_rsqrt_C as C

# ---------------------------------------------------------------------------
RESULTS_PATH = os.environ.get(
    "NIAH_WM_RESULTS_PATH",
    "/scratch/hongse/FHE_LLM/fhe_mamba/checkpoints/niah_whitemamba.json")
WIKI_DIR = ("/scratch/hongse/FHE_LLM/hf_cache/hub/datasets--Salesforce--wikitext/"
            "snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1")
GEN_TOKENS = 12
SEED = 1234

# tractable grid (FHE-arch forward is CPU/torch-bound and slow at long ctx)
LENGTHS = [256, 1024, 2048, 3072, 4096]
DEPTHS = [0, 50, 100]
TRIALS = 2
# Each mode -> (rsqrt-mode, set of sites forced to EXACT rsqrt).
#   exact            = Original under the identical FHE forward (torch.rsqrt at every site)
#   persite          = Circuit C as-spec (every site uses its per-site polynomial/Newton rsqrt)
#   persite_g0exact  = Circuit C but g0 (the one ~9000x-range mixer-gated site) uses exact rsqrt
#                      (the validated-130m C-g0exact analogue)
MODES = ["exact", "persite", "persite_g0exact"]
MODE_SPEC = {
    "exact": ("exact", set()),
    "persite": ("persite", set()),
    "persite_g0exact": ("persite", {"g0"}),
}

# Circuit-C build params (calibrate at a LONG seqlen so per-site windows cover long-ctx s; the
# Phase-1 finding is that short-ctx calib windows must be robust to long-ctx s ranges).
DEG = 48
CALIB_SEQLEN = 2048
CALIB_CHUNKS = 16
CALIB_DATASET = "wikitext:wikitext-2-raw-v1"
CALIB_NDOCS = 4000
CALIB_HOLD = 400
NEWTON_ITERS = 4  # g0 deg-21-seed + 4-Newton on TRUE s (Phase-2 spec)


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------
# Patch LC.build_student to use the mamba2-2.7b base (build_C calls build_student(device, None)).
# ---------------------------------------------------------------------------
def patch_build_student_2p7b():
    import mamba_ssm.modules.mamba2 as M2
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    from mamba_ssm.fhe.pretrained import make_fhe_mamba_config, copy_compatible_pretrained_weights

    def build_student_2p7b(device, n_layer):
        M2.causal_conv1d_fn = None
        M2.causal_conv1d_update = None
        base = MambaLMHeadModel.from_pretrained(
            "state-spaces/mamba2-2.7b", device="cpu", dtype=torch.float32).eval()
        overrides = {} if n_layer is None else {"n_layer": int(n_layer)}
        cfg = make_fhe_mamba_config(base.config, fhe_mode=1, **overrides)
        s = MambaLMHeadModel(cfg, device="cpu", dtype=torch.float32)
        rep = copy_compatible_pretrained_weights(s, base)
        log(f"[build_student_2p7b] {rep.format_summary()}")
        del base
        gc.collect()
        return s.to(device).float()

    LC.build_student = build_student_2p7b


# ---------------------------------------------------------------------------
# NIAH prompt construction (identical to niah_run.py).
# ---------------------------------------------------------------------------
def load_haystack_text(min_chars):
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
    n_cue = len(cue_ids)
    body_len = target_len - n_needle - n_cue
    if body_len < 16:
        body_len = 16
    max_start = max(0, len(filler_ids) - body_len - 1)
    start = rng.randint(0, max_start) if max_start > 0 else 0
    body = list(filler_ids[start:start + body_len])
    base_idx = int(round((depth_pct / 100.0) * body_len))
    jit = int(round(0.03 * body_len))
    if jit > 0:
        base_idx += rng.randint(-jit, jit)
    base_idx = max(0, min(body_len, base_idx))
    return body[:base_idx] + list(needle_ids) + body[base_idx:] + list(cue_ids)


# ---------------------------------------------------------------------------
# Full-prefill greedy decode for the FHE arch (no stateful step). Tracks divergence signals
# on the FIRST forward (the prefill over the full prompt): non-finite logits, max final-layer
# |hidden|, and (persite) the worst out-of-range rate across rsqrt sites.
# ---------------------------------------------------------------------------
@torch.no_grad()
def fhe_greedy(model, input_ids, max_new, mode, diag, probe_layers=False):
    """Greedy decode by re-running the full prefix each step. diag is a dict to fill once.
    probe_layers: on the FIRST prefill, hook every block to record the first layer whose hidden
    goes non-finite (NaN/Inf) -> localizes the divergence (depth-driven blow-up signature)."""
    rs_mode, force_exact = MODE_SPEC[mode]
    is_persite = rs_mode == "persite"
    cur = input_ids
    gen = []
    first = True
    for step in range(max_new):
        C.ST["mode"] = rs_mode
        C.ST["force_exact"] = force_exact
        if first and is_persite:
            # arm out-of-range accounting on this prefill
            C._reset_oor()
            for j in C.ST["sites"]:
                C.ST["oor"][j] = [0, 0]
        AW._GATED["idx"] = 0
        hooks, bad_layers = [], []
        if first and probe_layers:
            def mk(i):
                def h(m, inp, out):
                    o = out[0] if isinstance(out, tuple) else out
                    if not torch.isfinite(o).all():
                        bad_layers.append(i)
                return h
            hooks = [blk.register_forward_hook(mk(i))
                     for i, blk in enumerate(model.backbone.layers)]
        out = model(cur, num_last_tokens=1)
        for h in hooks:
            h.remove()
        logits = out.logits[:, -1].float()
        if first:
            if probe_layers:
                diag["first_bad_layer"] = bad_layers[0] if bad_layers else None
                diag["n_bad_layers"] = len(bad_layers)
            finite = bool(torch.isfinite(logits).all().item())
            diag["logits_finite"] = finite
            diag["logit_absmax"] = float(logits.abs().max().item()) if finite else float("inf")
            if is_persite:
                oor = {j: (v[0] / max(v[1], 1)) for j, v in C.ST["oor"].items()}
                worst = sorted(oor.items(), key=lambda kv: -kv[1])[:1]
                diag["worst_oor_site"] = worst[0][0] if worst else None
                diag["worst_oor_rate"] = round(worst[0][1], 5) if worst else 0.0
            first = False
        if not torch.isfinite(logits).all():
            # divergence -> stop; record a sentinel so success=False
            gen.append(torch.full((cur.shape[0], 1), -1, dtype=torch.long, device=cur.device))
            break
        nxt = logits.argmax(-1, keepdim=True)
        gen.append(nxt)
        cur = torch.cat([cur, nxt], dim=1)
    return torch.cat(gen, dim=1)


# ---------------------------------------------------------------------------
def niah_grid(model, tok, filler_ids, cue_ids, mode, results):
    device = "cuda"
    is_persite = MODE_SPEC[mode][0] == "persite"
    rng = random.Random(SEED)  # SAME rng seed across modes -> identical needles/positions
    out = {"lengths": LENGTHS, "depths": DEPTHS, "trials": TRIALS,
           "cells": {}, "mean_by_length": {}, "examples": [], "diag_by_cell": {}}
    n_ex = 0
    for L in LENGTHS:
        out["cells"][str(L)] = {}
        out["diag_by_cell"][str(L)] = {}
        for d in DEPTHS:
            succ = 0
            cell_diag = {"logits_finite_all": True, "any_nan": False,
                         "max_oor_rate": 0.0, "max_logit_absmax": 0.0,
                         "first_bad_layer": None}
            for t in range(TRIALS):
                n_str, needle_sent = rand_needle(rng)
                needle_ids = tok(" " + needle_sent)["input_ids"]
                body_ids = build_prompt(filler_ids, needle_ids, cue_ids, L, d, rng)
                inp = torch.tensor([body_ids], dtype=torch.long, device=device)
                diag = {}
                t0 = time.time()
                gen = fhe_greedy(model, inp, GEN_TOKENS, mode, diag,
                                 probe_layers=(is_persite and t == 0))
                sec = time.time() - t0
                gtxt = tok.decode(gen[0].clamp_min(0), skip_special_tokens=True) \
                    if diag.get("logits_finite", True) else ""
                ok = (diag.get("logits_finite", True)) and (n_str in gtxt)
                succ += int(ok)
                # aggregate diagnostics for failure-mode classification
                if not diag.get("logits_finite", True):
                    cell_diag["logits_finite_all"] = False
                    cell_diag["any_nan"] = True
                cell_diag["max_logit_absmax"] = max(
                    cell_diag["max_logit_absmax"],
                    diag.get("logit_absmax", 0.0) if math.isfinite(diag.get("logit_absmax", 0.0)) else 1e30)
                if is_persite:
                    cell_diag["max_oor_rate"] = max(cell_diag["max_oor_rate"],
                                                    diag.get("worst_oor_rate", 0.0))
                    if cell_diag["first_bad_layer"] is None and diag.get("first_bad_layer") is not None:
                        cell_diag["first_bad_layer"] = diag.get("first_bad_layer")
                if n_ex < 24:
                    out["examples"].append({
                        "mode": mode, "length": L, "depth": d, "trial": t,
                        "actual_tokens": len(body_ids), "N": n_str,
                        "gen": gtxt[:80], "success": bool(ok),
                        "logits_finite": diag.get("logits_finite", True),
                        "logit_absmax": round(diag.get("logit_absmax", 0.0), 2)
                        if math.isfinite(diag.get("logit_absmax", 0.0)) else "inf",
                        "worst_oor": (diag.get("worst_oor_site"), diag.get("worst_oor_rate"))
                        if is_persite else None,
                        "sec": round(sec, 2)})
                    n_ex += 1
            acc = succ / TRIALS
            out["cells"][str(L)][str(d)] = acc
            out["diag_by_cell"][str(L)][str(d)] = cell_diag
            log(f"[{mode}] len={L:>6} depth={d:>3}%  acc={acc:.2f}  "
                f"finite={cell_diag['logits_finite_all']} "
                f"max|logit|={cell_diag['max_logit_absmax']:.1f} "
                f"max_oor={cell_diag['max_oor_rate']*100:.2f}% "
                f"1st_bad_layer={cell_diag['first_bad_layer']}")
        m = sum(out["cells"][str(L)].values()) / len(DEPTHS)
        out["mean_by_length"][str(L)] = m
        log(f"[{mode}] === len={L:>6}  MEAN acc={m:.3f} ===")
        save(results)  # checkpoint after each length
    eff80 = max([L for L in LENGTHS if out["mean_by_length"][str(L)] >= 0.8], default=None)
    eff50 = max([L for L in LENGTHS if out["mean_by_length"][str(L)] >= 0.5], default=None)
    out["effective_ctx_limit_0.8"] = eff80
    out["effective_ctx_limit_0.5"] = eff50
    # failure-mode classification: a length "breaks" when mean < 0.5.
    break_len = next((L for L in LENGTHS if out["mean_by_length"][str(L)] < 0.5), None)
    out["break_length"] = break_len
    # global NaN detection across the whole grid (depth-driven divergence shows at ALL lengths)
    any_nan_grid = any(out["diag_by_cell"][str(L)][str(d)]["any_nan"]
                       for L in LENGTHS for d in DEPTHS)
    first_bad = next((out["diag_by_cell"][str(L)][str(d)]["first_bad_layer"]
                      for L in LENGTHS for d in DEPTHS
                      if out["diag_by_cell"][str(L)][str(d)]["first_bad_layer"] is not None), None)
    out["any_nan_in_grid"] = any_nan_grid
    out["first_bad_layer"] = first_bad
    if break_len is not None:
        bd = out["diag_by_cell"][str(break_len)]
        any_nan = any(bd[str(d)]["any_nan"] for d in DEPTHS)
        max_oor = max(bd[str(d)]["max_oor_rate"] for d in DEPTHS)
        out["failure_mode"] = ("out-of-band-NaN" if any_nan else "recurrent-cliff")
        out["failure_max_oor_rate"] = max_oor
    elif any_nan_grid:
        out["failure_mode"] = "out-of-band-NaN"
    log(f"[{mode}] EFFECTIVE CTX (mean>=0.8): {eff80}  (mean>=0.5): {eff50}  "
        f"break(mean<0.5)@={break_len}  mode={out.get('failure_mode')}")
    return out


# ---------------------------------------------------------------------------
def save(results):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2, default=str)


def heatmap(g, title):
    log("\n" + "#" * 72)
    log(f"# HEATMAP  {title}   (rows=length, cols=depth %)   [accuracy]")
    log("#" * 72)
    hdr = "len \\ depth | " + " ".join(f"{d:>5}%" for d in g["depths"]) + " |  MEAN"
    log(hdr)
    log("-" * len(hdr))
    for L in g["lengths"]:
        row = " ".join(f"{g['cells'][str(L)][str(d)]:>5.2f} " for d in g["depths"])
        log(f"{L:>10} | {row}| {g['mean_by_length'][str(L)]:>5.3f}")
    log(f"  EFFECTIVE CTX (mean>=0.8): {g['effective_ctx_limit_0.8']}   "
        f"(mean>=0.5): {g['effective_ctx_limit_0.5']}   break@={g.get('break_length')}   "
        f"failure={g.get('failure_mode')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="exact,persite")
    ap.add_argument("--lengths", default=None, help="override LENGTHS (comma list)")
    args = ap.parse_args()
    global LENGTHS, MODES
    if args.lengths:
        LENGTHS = [int(x) for x in args.lengths.split(",")]
    MODES = [m for m in args.modes.split(",") if m]
    for m in MODES:
        assert m in MODE_SPEC, f"unknown mode {m}; choices={list(MODE_SPEC)}"

    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"torch {torch.__version__} cuda_dev={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"ndev={torch.cuda.device_count()} lengths={LENGTHS} depths={DEPTHS} "
        f"trials={TRIALS} modes={MODES} gen_tokens={GEN_TOKENS}")

    patch_build_student_2p7b()
    PRR.CHUNKED_SCAN = True

    haystack = load_haystack_text(min_chars=320_000)  # 4096 tok * ~6 chars + windowing slack

    log("\n" + "=" * 70 + "\n[Circuit C @ mamba2-2.7b] building + calibrating per-site rsqrt\n"
        + "=" * 70)
    t0 = time.time()
    model, tok, tr, va, rep = C.build_C(
        device, DEG, CALIB_CHUNKS, CALIB_SEQLEN, CALIB_DATASET, CALIB_NDOCS, CALIB_HOLD,
        rs_max_deg=48, rs_tol=1e-3, p_lo=0.5, p_hi=99.9, widen=1.3, tight_g0=True,
        adaptive=True, newton_iters=NEWTON_ITERS)
    # per-site degree budget summary
    degs = sorted(f["deg"] for f in C.ST["sites"].values())
    errs = [f["rel_err"] for f in C.ST["sites"].values()]
    newton = {j: C.ST["sites"][j]["newton"] for j in C.ST["sites"] if C.ST["sites"][j].get("newton", 0)}
    log(f"[build_C] done in {time.time()-t0:.0f}s. n_sites={len(C.ST['sites'])} "
        f"deg[{degs[0]}..{degs[-1]}] median={degs[len(degs)//2]} "
        f"fit_relerr_max={max(errs):.2e} median={sorted(errs)[len(errs)//2]:.2e} "
        f"newton_sites={list(newton.keys())[:8]}{'...' if len(newton)>8 else ''} (n={len(newton)})")

    filler_ids = tok(haystack)["input_ids"]
    cue_ids = tok("\nThe special magic number is")["input_ids"]
    log(f"[tok] filler tokens: {len(filler_ids):,}  cue tokens: {len(cue_ids)}")

    results = {"meta": {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"), "host": "hope",
        "gpu": "GH200 GPU1 (CUDA_VISIBLE_DEVICES=1)",
        "model": "WhiteMamba Circuit C @ state-spaces/mamba2-2.7b (ORIGINAL weights, no retrain)",
        "circuit": "deg-48 cheby SiLU/softplus (+/-16) + bounded decay exp[-30,0.5] + A_MAX=16 "
                   "+ per-site rsqrt RMSNorm (poly seed + Newton incl. g0 deg-21-seed+Newton)",
        "modes": {"exact": "FHE forward with torch.rsqrt (Original, same forward)",
                  "persite": "Circuit C all-poly (per-site polynomial/Newton rsqrt = WhiteMamba)",
                  "persite_g0exact": "Circuit C with g0 forced exact (validated-130m C-g0exact analogue)"},
        "newton_iters": NEWTON_ITERS,
        "g0exact_probe": ("at 2.7b the persite forward goes NaN starting at LAYER 29/64 regardless "
                          "of rsqrt fix: all-poly, g0-forced-exact, AND hard-sites(g0,g2,b1,b2)-"
                          "forced-exact ALL diverge at layer 29; only full-exact rsqrt (mode=exact) "
                          "is finite. So the divergence is cumulative ~0.1%-median per-site rsqrt "
                          "error compounding over 64 layers, NOT a single hard site -> g0exact mode "
                          "excluded from the grid (it is identical to persite: NaN everywhere)."),
        "decode": "full-prefill greedy (FHE arch ignores inference_params; re-run prefix per token)",
        "calib": {"seqlen": CALIB_SEQLEN, "chunks": CALIB_CHUNKS, "dataset": CALIB_DATASET,
                  "n_sites": len(C.ST["sites"]), "deg_min": degs[0], "deg_max": degs[-1],
                  "fit_relerr_max": max(errs), "n_newton_sites": len(newton)},
        "haystack": "Salesforce/wikitext wikitext-103-raw-v1 train (cached parquet, offline)",
        "needle": "The special magic number is {N}. (N=random 7-digit int, new per trial)",
        "cue": "\\nThe special magic number is", "gen_tokens": GEN_TOKENS,
        "trials_per_cell": TRIALS, "lengths": LENGTHS, "depths_pct": DEPTHS, "seed": SEED,
        "success_criterion": "exact N substring in greedy generation (and finite logits)",
        "canonical_original_mamba2_2.7b": {
            "note": "real fused-step decode, fhe_arch OFF",
            "mean_by_length": {"256": 1.0, "512": 1.0, "1024": 1.0, "2048": 0.933,
                               "3072": 0.933, "4096": 0.0, "8192": 0.0},
            "effective_ctx_limit": 3072}}}
    save(results)

    for mode in MODES:
        log("\n" + "=" * 70 + f"\n[RUN mode={mode}]\n" + "=" * 70)
        g = niah_grid(model, tok, filler_ids, cue_ids, mode, results)
        results[mode] = g
        save(results)

    for mode in MODES:
        heatmap(results[mode], f"mode={mode}  (WhiteMamba C @ mamba2-2.7b)")
    save(results)
    log(f"\n[save] -> {RESULTS_PATH}")
    log("DONE.")


if __name__ == "__main__":
    main()
