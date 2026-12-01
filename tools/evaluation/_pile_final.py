"""FINAL Pile-val ppl per Mamba-2 scale: Original (exact) at the PUBLISHED protocol +
WhiteMamba circuit C fidelity at the FHE-faithful regime. Appends one scale to pile_ppl.json.

Two measurements per scale (WM_MODEL selects the scale):

  (A) PUBLISHED protocol  -- reproduces the published Mamba-2 Pile ppl:
      official Pile val set (mit-han-lab/pile-val-backup:validation), seqlen 2048,
      native-order continuous EOS-separated non-overlapping windows, 1500 windows
      (~3.07M tokens). Reports ppl_exact (Original = exact-rsqrt circuit) and teacher_ppl
      (true Mamba-2 bf16). VALIDATED: 130m exact=10.46 / teacher=10.52 vs published 10.48.

  (B) WhiteMamba circuit C fidelity -- the regime where the no-retrain per-site rsqrt is
      numerically faithful and where the FIDESlib FHE run was certified (seqlen 128).
      seqlen 128, 1000 windows (~127k tokens), clamp-to-band. Reports ppl_exact_128,
      ppl_persite_128, delta. (Circuit C's no-retrain per-site rsqrt develops a rare
      out-of-band catastrophic tail at the long seqlen-2048 context -- see report --
      so the faithful WhiteMamba(C) delta is measured at the certified seqlen-128 regime.)

  WM_MODEL=state-spaces/mamba2-370m python _pile_final.py --tag 370m
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, "tools")
sys.path.insert(0, ".")
import _g1ladder_wm_model_override  # noqa: F401
import _g1ladder_pile_ppl as PP
import persite_rsqrt_C as P
import fhe_lm_convert as LC

OUT = "/scratch/hongse/FHE_LLM/fhe_mamba/checkpoints/g1ladder/pile_ppl.json"


def capped(x, c=50.0):
    return math.exp(min(float(x), c))


@torch.no_grad()
def ce_all(model, va, device):
    out = []
    for w in va:
        P.AW._GATED["idx"] = 0
        ids = torch.tensor([w], device=device)
        lg = model(ids).logits.float()
        out.append(F.cross_entropy(lg[0, :-1], ids[0, 1:], reduction="none").cpu())
    return torch.cat(out)


def measure_exact_teacher(device, model_name, deg, seqlen, val_chunks, calib):
    """Protocol A: Original exact-rsqrt ppl + true-teacher ppl, published seqlen-2048."""
    PP._CFG["calib"] = calib
    PP._CFG["val"] = val_chunks
    P.ST["clamp_to_band"] = True
    P.ST["force_exact"] = set()
    model, tok, tr, va, rep = P.build_C(
        device, deg, calib, seqlen, "mit-han-lab/pile-val-backup", 10**9, 0,
        rs_max_deg=63, rs_tol=1e-3, p_lo=0.5, p_hi=99.9, widen=1.3,
        tight_g0=True, adaptive=True, newton_iters=4)
    P.ST["mode"] = "exact"
    ce_e = ce_all(model, va, device)
    ntok = ce_e.numel()
    del model
    torch.cuda.empty_cache()
    teacher = LC.build_teacher(device)
    ce_t = ce_all(teacher, va, device)
    del teacher
    torch.cuda.empty_cache()
    return dict(seqlen=seqlen, n_val_chunks=len(va), n_tokens=ntok,
                ppl_exact=capped(ce_e.mean()), teacher_ppl=capped(ce_t.mean()),
                median_nll_exact=float(ce_e.median()),
                median_nll_teacher=float(ce_t.median()))


def measure_persite_fidelity(device, deg, seqlen, val_chunks, calib):
    """Protocol B: circuit C vs exact at the faithful seqlen-128 regime."""
    PP._CFG["calib"] = calib
    PP._CFG["val"] = val_chunks
    P.ST["clamp_to_band"] = True
    P.ST["force_exact"] = set()
    model, tok, tr, va, rep = P.build_C(
        device, deg, calib, seqlen, "mit-han-lab/pile-val-backup", 10**9, 0,
        rs_max_deg=63, rs_tol=1e-3, p_lo=0.5, p_hi=99.9, widen=1.3,
        tight_g0=True, adaptive=True, newton_iters=4)
    m = P.agreement_and_ppl(model, va, 8, device, len(va) + 5)
    nr = [j for j in P.ST["sites"] if P.ST["sites"][j].get("newton", 0)]
    del model
    torch.cuda.empty_cache()
    return dict(seqlen=seqlen, n_val_chunks=len(va), n_tokens=len(va) * seqlen,
                ppl_exact=m["ppl_exact"], ppl_persite=m["ppl_persite"],
                ppl_delta_pct=100.0 * (m["ppl_persite"] - m["ppl_exact"]) / m["ppl_exact"],
                top1_agree=m["top1"], nr_sites=nr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--deg", type=int, default=48)
    ap.add_argument("--pub-seqlen", type=int, default=2048)
    ap.add_argument("--pub-val-chunks", type=int, default=1500)
    ap.add_argument("--fid-seqlen", type=int, default=128)
    ap.add_argument("--fid-val-chunks", type=int, default=1000)
    ap.add_argument("--calib", type=int, default=96)
    args = ap.parse_args()
    device = "cuda"
    model_name = os.environ.get("WM_MODEL", "state-spaces/mamba2-130m")

    t0 = time.time()
    A = measure_exact_teacher(device, model_name, args.deg, args.pub_seqlen,
                              args.pub_val_chunks, args.calib)
    print(f"[{args.tag}] (A published, {time.time()-t0:.0f}s) "
          f"exact={A['ppl_exact']:.4f} teacher={A['teacher_ppl']:.4f}", flush=True)
    t1 = time.time()
    B = measure_persite_fidelity(device, args.deg, args.fid_seqlen,
                                 args.fid_val_chunks, args.calib)
    print(f"[{args.tag}] (B fidelity sl{args.fid_seqlen}, {time.time()-t1:.0f}s) "
          f"exact={B['ppl_exact']:.4f} persite={B['ppl_persite']:.4f} "
          f"delta={B['ppl_delta_pct']:+.3f}% top1={B['top1_agree']*100:.2f}%", flush=True)

    entry = dict(model=model_name, deg=args.deg, published_protocol=A, fidelity_protocol=B)
    # accumulate into pile_ppl.json
    all_res = {}
    if os.path.exists(OUT):
        try:
            all_res = json.load(open(OUT))
        except Exception:
            all_res = {}
    all_res[args.tag] = entry
    json.dump(all_res, open(OUT, "w"), indent=2, default=str)
    print(f"[{args.tag}] wrote {OUT}", flush=True)
    print(json.dumps(entry, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
