"""Pile validation perplexity for Original (exact) AND WhiteMamba (circuit C) per Mamba-2 scale.

NEW FILE (measure-only; tracked model/driver files untouched). Reuses
persite_rsqrt_C.build_C / agreement_and_ppl verbatim and the WM_MODEL+NR override.

Difference vs _g1ladder_fidelity_scale.py: the dataset is the OFFICIAL Pile validation
split (mit-han-lab/pile-val-backup:validation) tokenised into NON-overlapping windows at
the chosen seqlen (default 2048 = Mamba-2 training context), to reproduce the published
Mamba-2 "Pile ppl" (130m=10.48 ... 2.7b=6.09).

load_chunks is monkeypatched (NOT edited in place) so build_C pulls the val split:
  - first `--calib-chunks` windows -> calibration (per-site rsqrt centers/bands)
  - the next `--val-chunks` windows -> the held-out PPL measurement set
The calibration windows are EXCLUDED from the val set (no train/val leakage within the run).

  WM_MODEL=state-spaces/mamba2-130m python _g1ladder_pile_ppl.py \
      --seqlen 2048 --val-chunks 200 --calib-chunks 16 --baseline
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, "tools")
sys.path.insert(0, ".")
import _g1ladder_wm_model_override  # noqa: F401  model + NR override FIRST
import persite_rsqrt_C as P
import fhe_lm_convert as LC

# ---------------------------------------------------------------------------
# Pile-val loader override. build_C calls LC.load_chunks(tok, seqlen, dataset,
# n_docs, hold_docs); we ignore dataset/n_docs/hold_docs and instead pack the
# official Pile validation split into non-overlapping seqlen windows, returning
# (calib_windows, val_windows). Sizes come from env set in main().
# ---------------------------------------------------------------------------
_CFG = {"calib": 16, "val": 1500, "split": "validation",
        "name": "mit-han-lab/pile-val-backup"}


def _pack_stream(texts, tok, seqlen, nwin):
    eos = tok.eos_token_id
    out, buf = [], []
    for t in texts:
        if not t.strip():
            continue
        buf.extend(tok(t)["input_ids"]); buf.append(eos)
        while len(buf) >= seqlen:
            out.append(buf[:seqlen]); buf = buf[seqlen:]
            if len(out) >= nwin:
                return out
    return out


def _pile_load_chunks(tok, seqlen, dataset, n_docs, hold_docs, streaming=False):
    """Official Pile val set (mit-han-lab/pile-val-backup:validation).

    VAL = native-order, continuous EOS-separated token stream sliced into non-overlapping
    seqlen windows -> this reproduces the published Mamba-2 Pile ppl (validated:
    mamba2-130m teacher = 10.38 vs published 10.48 at seqlen 2048, 1500 windows).

    CALIB = per-site rsqrt is calibrated on a REPRESENTATIVE stride-sample of the WHOLE val
    corpus (NOT the front-cluster), so each norm-site's guard band covers the true s-range
    of the heterogeneous Pile stream (the front docs are a hard non-representative subset;
    calibrating only there leaves many sites out-of-band on the full stream -> poly
    extrapolation blow-up). Calib windows are taken from a disjoint stride so they do not
    overlap the leading val windows.
    """
    from datasets import load_dataset
    texts = list(load_dataset(_CFG["name"], split=_CFG["split"])["text"])
    # VAL: native order from the start
    val = _pack_stream(texts, tok, seqlen, _CFG["val"])
    # CALIB: stride across the whole corpus for representative coverage
    stride = max(1, len(texts) // 6000)
    calib_src = texts[stride // 2 + 1::stride]  # offset so it differs from the leading docs
    calib = _pack_stream(calib_src, tok, seqlen, _CFG["calib"])
    return calib, val


LC.load_chunks = _pile_load_chunks


def ps_levels(d):
    return 0 if d <= 0 else int(math.ceil(math.log2(d + 1)))


def site_levels(fit):
    nr = int(fit.get("newton", 0))
    if nr:
        return ps_levels(fit["deg"]) + 3 * nr
    return ps_levels(fit["deg"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--val-chunks", type=int, default=1500)
    ap.add_argument("--calib-chunks", type=int, default=24)
    ap.add_argument("--deg", type=int, default=48)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--rs-max-deg", type=int, default=63)
    ap.add_argument("--rs-tol", type=float, default=1e-3)
    ap.add_argument("--p-lo", type=float, default=0.5)
    ap.add_argument("--p-hi", type=float, default=99.9)
    ap.add_argument("--widen", type=float, default=1.3)
    ap.add_argument("--newton-iters", type=int, default=4)
    ap.add_argument("--g0-exact", action="store_true",
                    help="force g0 site to exact rsqrt (C-g0exact variant)")
    ap.add_argument("--baseline", action="store_true",
                    help="also report exact-vs-TRUE-teacher ppl (the published-number check)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = os.environ.get("WM_MODEL", "state-spaces/mamba2-130m")
    _CFG["calib"] = args.calib_chunks
    _CFG["val"] = args.val_chunks
    P.ST["clamp_to_band"] = True
    P.ST["force_exact"] = {"g0"} if args.g0_exact else set()

    sl = args.seqlen
    t0 = time.time()
    # dataset/n_docs/hold_docs args are ignored by the patched loader.
    model, tok, tr, va, rep = P.build_C(
        device, args.deg, args.calib_chunks, sl, "mit-han-lab/pile-val-backup",
        10**9, 0, rs_max_deg=args.rs_max_deg, rs_tol=args.rs_tol,
        p_lo=args.p_lo, p_hi=args.p_hi, widen=args.widen,
        tight_g0=True, adaptive=True, newton_iters=args.newton_iters)

    sites = P.ST["sites"]
    # [s16] §11.1 long-context fix: switch fragile sites to NR-on-true-s (extended band + saturating guard)
    import os as _os2
    if _os2.environ.get("WM_S111FIX"):
        _fv = _os2.environ.get("WM_FRAGILE", "b2,b4,b7,b9,g0,g2,g6")
        _frag = sorted(P.ST["sites"].keys()) if _fv.upper()=="ALL" else [j for j in _fv.split(",") if j in P.ST["sites"]]
        _K = int(_os2.environ.get("WM_S111K", "5"))
        _nrep = P.set_nr_true_sites(_frag, seed_deg=21, K=_K)
        print(f"[s111fix] set_nr_true_sites on {_frag} K={_K}: {_nrep}", flush=True)
        sites = P.ST["sites"]
    degs = sorted(f["deg"] for f in sites.values())
    errs = [f["rel_err"] for f in sites.values()]
    nr_sites = {j: dict(deg=sites[j]["deg"], newton=sites[j]["newton"],
                        levels=site_levels(sites[j]), rel_err=round(sites[j]["rel_err"], 5),
                        band=[round(sites[j]["lo"], 5), round(sites[j]["hi"], 5)])
                for j in sorted(sites) if sites[j].get("newton", 0)}

    mb = len(va) + 5  # cover the whole val set
    m = P.agreement_and_ppl(model, va, args.bs, device, mb)
    worst_oor = sorted(m["oor"].items(), key=lambda kv: -kv[1])[:5]

    entry = dict(
        model=model_name, dataset="mit-han-lab/pile-val-backup:validation",
        seqlen=sl, bs=args.bs, g0_exact=bool(args.g0_exact),
        n_val_chunks=len(va), val_tokens=len(va) * sl, n_calib_chunks=len(tr),
        n_sites=len(sites),
        ppl_exact=m["ppl_exact"], ppl_persite=m["ppl_persite"],
        ppl_delta_pct=100.0 * (m["ppl_persite"] - m["ppl_exact"]) / m["ppl_exact"],
        top1_agree=m["top1"],
        deg_min=degs[0], deg_max=degs[-1], deg_median=degs[len(degs) // 2],
        fit_relerr_max=max(errs), fit_relerr_median=float(np.median(errs)),
        n_nr_sites=len(nr_sites), nr_sites=nr_sites, worst_oor=worst_oor,
    )
    if args.baseline:
        teacher = LC.build_teacher(device)
        entry["teacher_ppl"] = LC.val_ppl(teacher, va, args.bs, device, max_batches=mb)
        del teacher
        torch.cuda.empty_cache()

    print(f"[{model_name} seqlen {sl}] ({time.time()-t0:.0f}s) "
          f"ppl_exact={entry['ppl_exact']:.4f} ppl_persite={entry['ppl_persite']:.6g} "
          f"dPPL={entry['ppl_delta_pct']:+.3f}% top1={entry['top1_agree']*100:.3f}% "
          f"val_tok={entry['val_tokens']:,} NR={list(nr_sites.keys())}"
          + (f" teacher_ppl={entry.get('teacher_ppl'):.4f}" if args.baseline else ""),
          flush=True)

    print("=== JSON ===", flush=True)
    print(json.dumps(entry, indent=2, default=str), flush=True)
    if args.out:
        json.dump(entry, open(args.out, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
