"""Per-scale circuit-C fidelity (Step 1 + Step 2): re-calibrate per-site rsqrt for THIS model,
then verify C-vs-exact-rsqrt fidelity (top1 agreement + ΔPPL) and dump the per-site degree budget
+ the NR (g0-class) site list with their CKKS levels.

NEW FILE — reuses persite_rsqrt_C.build_C / agreement_and_ppl verbatim; only adds the WM_MODEL +
NR-default override and a degree/level report. Circuit C here is the FAITHFUL one:
  original weights + deg-48 cheby SiLU/softplus(+/-16) + bounded exp[-30,0.5] (A_MAX=16)
  + per-(layer,site) rsqrt: poly sites (adaptive deg up to rs-max-deg, clamp-to-band) and
    g0-class hard sites = band-clamped deg-21 SEED + 4 NR on TRUE s (auto-detected by within-site range).

  WM_MODEL=state-spaces/mamba2-370m python _g1ladder_fidelity_scale.py \
      --seqlens 128,512 --calib-chunks 24 --max-batches 40 --bs 4 [--baseline]
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, "tools")
sys.path.insert(0, ".")
import _g1ladder_wm_model_override  # noqa: F401  import FIRST (model + NR override)
import persite_rsqrt_C as P
import fhe_lm_convert as LC


def ps_levels(d):
    return 0 if d <= 0 else int(math.ceil(math.log2(d + 1)))


def site_levels(fit, seed_deg_default):
    """CKKS multiplicative-depth estimate for a site's rsqrt circuit.
    poly site: ps_levels(deg).  NR site: ps_levels(seed_deg) + 3*newton  (matches export_circuitC)."""
    nr = int(fit.get("newton", 0))
    if nr:
        return ps_levels(fit["deg"]) + 3 * nr
    return ps_levels(fit["deg"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqlens", default="128,512")
    ap.add_argument("--deg", type=int, default=48)
    ap.add_argument("--dataset", default="wikitext:wikitext-2-raw-v1")
    ap.add_argument("--n-docs", type=int, default=4000)
    ap.add_argument("--hold-docs", type=int, default=400)
    ap.add_argument("--calib-chunks", type=int, default=24)
    ap.add_argument("--max-batches", type=int, default=40)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--rs-max-deg", type=int, default=63)
    ap.add_argument("--rs-tol", type=float, default=1e-3)
    ap.add_argument("--p-lo", type=float, default=0.5)
    ap.add_argument("--p-hi", type=float, default=99.9)
    ap.add_argument("--widen", type=float, default=1.3)
    ap.add_argument("--newton-iters", type=int, default=4)
    ap.add_argument("--seed-deg", type=int, default=21)
    ap.add_argument("--baseline", action="store_true", help="also report exact-vs-TRUE-teacher ppl")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = os.environ.get("WM_MODEL", "state-spaces/mamba2-130m")
    P.ST["clamp_to_band"] = True
    P.ST["force_exact"] = set()

    results = {}
    for sl in [int(x) for x in args.seqlens.split(",")]:
        t0 = time.time()
        bs = args.bs if sl <= 512 else (2 if sl <= 1024 else 1)
        mb = args.max_batches if sl <= 512 else max(8, args.max_batches // (sl // 256))
        # build_C calibrates per-site rsqrt on THIS model (newton_iters passed through to the
        # overridden fit_all_sites -> g0-class sites auto-get deg-21 seed + NR).
        model, tok, tr, va, rep = P.build_C(
            device, args.deg, args.calib_chunks, sl, args.dataset, args.n_docs, args.hold_docs,
            rs_max_deg=args.rs_max_deg, rs_tol=args.rs_tol, p_lo=args.p_lo, p_hi=args.p_hi,
            widen=args.widen, tight_g0=True, adaptive=True, newton_iters=args.newton_iters)

        sites = P.ST["sites"]
        degs = sorted(f["deg"] for f in sites.values())
        errs = [f["rel_err"] for f in sites.values()]
        nr_sites = {j: dict(deg=sites[j]["deg"], newton=sites[j]["newton"],
                            levels=site_levels(sites[j], args.seed_deg),
                            rel_err=round(sites[j]["rel_err"], 5),
                            center=round(sites[j]["center"], 6),
                            band=[round(sites[j]["lo"], 5), round(sites[j]["hi"], 5)])
                    for j in sorted(sites) if sites[j].get("newton", 0)}
        poly_levels = [site_levels(sites[j], args.seed_deg) for j in sites if not sites[j].get("newton", 0)]
        per_site_deg = {j: sites[j]["deg"] for j in sorted(sites)}
        per_site_levels = {j: site_levels(sites[j], args.seed_deg) for j in sorted(sites)}
        n_fail_tol = sum(1 for e in errs if e > args.rs_tol)

        m = P.agreement_and_ppl(model, va, bs, device, mb)
        worst_oor = sorted(m["oor"].items(), key=lambda kv: -kv[1])[:5]

        entry = dict(
            model=model_name, seqlen=sl, bs=bs, max_batches=mb,
            n_val_chunks=len(va), n_train_chunks=len(tr), n_sites=len(sites),
            ppl_exact=m["ppl_exact"], ppl_persite=m["ppl_persite"],
            ppl_delta_pct=100.0 * (m["ppl_persite"] - m["ppl_exact"]) / m["ppl_exact"],
            top1_agree=m["top1"],
            deg_min=degs[0], deg_max=degs[-1], deg_median=degs[len(degs) // 2],
            fit_relerr_max=max(errs), fit_relerr_median=float(np.median(errs)),
            n_fail_tol=n_fail_tol,
            n_nr_sites=len(nr_sites), nr_sites=nr_sites,
            poly_levels_max=(max(poly_levels) if poly_levels else 0),
            nr_levels_max=(max(s["levels"] for s in nr_sites.values()) if nr_sites else 0),
            per_site_deg=per_site_deg, per_site_levels=per_site_levels,
            worst_oor=worst_oor,
        )
        if args.baseline:
            teacher = LC.build_teacher(device)
            entry["teacher_ppl"] = LC.val_ppl(teacher, va, bs, device, max_batches=mb)
            del teacher
            torch.cuda.empty_cache()
        results[sl] = entry
        print(f"[{model_name} seqlen {sl}] ({time.time()-t0:.0f}s) "
              f"ppl_exact={entry['ppl_exact']:.4f} ppl_persite={entry['ppl_persite']:.4f} "
              f"dPPL={entry['ppl_delta_pct']:+.3f}% top1={entry['top1_agree']*100:.3f}% "
              f"deg[{entry['deg_min']}..{entry['deg_max']}] fiterr_max={entry['fit_relerr_max']:.2e} "
              f"NRsites={list(nr_sites.keys())} (max {entry['nr_levels_max']} lv) "
              f"poly_max={entry['poly_levels_max']} lv"
              + (f" teacher_ppl={entry.get('teacher_ppl'):.4f}" if args.baseline else ""),
              flush=True)
        del model
        torch.cuda.empty_cache()

    print("=== JSON ===", flush=True)
    print(json.dumps(results, indent=2, default=str), flush=True)
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
