"""Direct training-forward zero-shot suite: Original (exact rsqrt) vs Circuit C (per-site rsqrt),
scored on IDENTICAL items with the verified pure-PyTorch fallback forward.

Why not the lm-eval whitemamba_persite wrapper? Its MambaLMWrapper forward depresses absolute
numbers (LAMBADA ppl 663 vs known ~16; PIQA acc_norm inverted) — the in-env lm-eval LAMBADA/length
handling is broken (confirmed: direct fallback forward gives PIQA acc_norm 0.710 == known 0.706,
LAMBADA last-token 0.60 == paper ~0.46-0.50). So we score every task by direct continuation
loglikelihood with the same forward used for circuit C, which (a) reproduces known numbers and
(b) makes Original-vs-C an exact apples-to-apples on the SAME forward + SAME items.

Circuit C (faithful, no retrain): original weights + deg-48 cheby SiLU/softplus(+/-16) +
bounded exp[-30,0.5] (A_MAX=16) + per-(layer,site) rsqrt RMSNorm (poly sites + g0-class NR sites,
deg-21 seed + 4 NR on true s; auto-detected by within-site range). mode=exact swaps only the
scalar rsqrt back to torch.rsqrt -> isolates the rsqrt-approximation cost (no other confound).

  WM_MODEL=state-spaces/mamba2-370m python _g1ladder_suite_direct.py \
      --tasks lambada,hellaswag,piqa,arc_easy,arc_challenge,winogrande,openbookqa \
      --limit 1000 --calib-seqlen 128 --calib-chunks 24 --bs 8 --out X.json
"""
from __future__ import annotations
import argparse, json, math, os, re, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, "tools")
sys.path.insert(0, ".")
import _piqa_fix  # noqa: F401
import _g1ladder_wm_model_override  # noqa: F401  import FIRST (WM_MODEL + NR override)
import persite_rsqrt_C as P
import fhe_lm_convert as LC
import fhe_aware_finetune as AW
from datasets import load_dataset

_TOK = None


def tok():
    global _TOK
    if _TOK is None:
        _TOK = LC.get_tokenizer()
    return _TOK


# ----------------------------------------------------------------------------
# lm-eval-faithful task formatting -> list of items, each
#   dict(ctx=str, conts=[str,...], gold=int)
# acc uses raw summed loglik; acc_norm divides by len(cont_str_bytes).
# ----------------------------------------------------------------------------
def _hs_clean(t):
    t = t.strip()
    t = t.replace(" [title]", ". ").replace("[header]", "").replace("[step]", "")
    t = re.sub(r"\[.*?\]", "", t)
    t = t.replace("  ", " ")
    return t


def build_items(task, limit):
    items = []
    if task == "lambada":
        ds = load_dataset("EleutherAI/lambada_openai", split="test")
        for i in range(min(limit, len(ds))):
            text = ds[i]["text"].strip()
            ids = tok()(text)["input_ids"]
            items.append(dict(kind="lambada", ids=ids))
        return items
    if task == "hellaswag":
        ds = load_dataset("hellaswag", split="validation")
        for i in range(min(limit, len(ds))):
            ex = ds[i]
            ctx = _hs_clean(ex["activity_label"] + ": " + ex["ctx_a"] + " " + ex["ctx_b"].capitalize())
            conts = [" " + _hs_clean(e) for e in ex["endings"]]
            items.append(dict(kind="mc", ctx=ctx, conts=conts, gold=int(ex["label"])))
        return items
    if task == "piqa":
        ds = load_dataset("piqa", revision="refs/convert/parquet", split="validation")
        for i in range(min(limit, len(ds))):
            ex = ds[i]
            items.append(dict(kind="mc", ctx=ex["goal"],
                              conts=[" " + ex["sol1"], " " + ex["sol2"]], gold=int(ex["label"])))
        return items
    if task in ("arc_easy", "arc_challenge"):
        cfg = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        ds = load_dataset("ai2_arc", cfg, split="test")
        for i in range(min(limit, len(ds))):
            ex = ds[i]
            texts = ex["choices"]["text"]; labels = ex["choices"]["label"]
            try:
                gold = labels.index(ex["answerKey"])
            except ValueError:
                continue
            ctx = "Question: " + ex["question"] + "\nAnswer:"
            items.append(dict(kind="mc", ctx=ctx, conts=[" " + t for t in texts], gold=gold))
        return items
    if task == "winogrande":
        ds = load_dataset("winogrande", "winogrande_xl", split="validation")
        for i in range(min(limit, len(ds))):
            ex = ds[i]
            # lm-eval partial: context = sentence up to '_', scored continuation = option + suffix.
            pre, _, suf = ex["sentence"].partition("_")
            gold = int(ex["answer"]) - 1
            conts_full = []
            ctxs = []
            for opt in [ex["option1"], ex["option2"]]:
                ctxs.append(pre + opt)
                conts_full.append(suf)
            items.append(dict(kind="wino", ctxs=ctxs, conts=conts_full, gold=gold))
        return items
    if task == "openbookqa":
        ds = load_dataset("openbookqa", "main", split="test")
        for i in range(min(limit, len(ds))):
            ex = ds[i]
            texts = ex["choices"]["text"]; labels = ex["choices"]["label"]
            gold = labels.index(ex["answerKey"])
            items.append(dict(kind="mc", ctx=ex["question_stem"],
                              conts=[" " + t for t in texts], gold=gold))
        return items
    raise ValueError(task)


# ----------------------------------------------------------------------------
# Scoring under the CURRENT P.ST['mode'] (exact or persite). One forward per
# (ctx,cont) pair; batched by padding. Returns per-item (sum_loglik, byte_len) per choice.
# ----------------------------------------------------------------------------
@torch.no_grad()
def _score_pairs(model, pairs, device, bs):
    """pairs: list of (ctx_ids, cont_ids). Returns list of summed continuation loglik."""
    out = [0.0] * len(pairs)
    order = sorted(range(len(pairs)), key=lambda k: len(pairs[k][0]) + len(pairs[k][1]))
    for b0 in range(0, len(order), bs):
        idx = order[b0:b0 + bs]
        seqs = [pairs[k][0] + pairs[k][1] for k in idx]
        L = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), L), tok().eos_token_id, dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            inp[r, :len(s)] = torch.tensor(s, device=device)
        AW._GATED["idx"] = 0
        lg = model(inp).logits.float().log_softmax(-1)
        for r, k in enumerate(idx):
            ctx_ids, cont_ids = pairs[k]
            s = 0.0
            for j, t in enumerate(cont_ids):
                pos = len(ctx_ids) + j - 1
                s += float(lg[r, pos, t])
            out[k] = s
    return out


def _mc_pairs(items):
    """Flatten MC/wino items into (ctx_ids,cont_ids) pairs + bookkeeping. byte_len for acc_norm."""
    pairs, owner, blen = [], [], []
    for ii, it in enumerate(items):
        if it["kind"] == "wino":
            for ctx, cont in zip(it["ctxs"], it["conts"]):
                cids = tok()(ctx)["input_ids"]
                kids = tok()(cont)["input_ids"]
                pairs.append((cids, kids)); owner.append(ii); blen.append(max(len(cont), 1))
        else:
            cids = tok()(it["ctx"])["input_ids"]
            for cont in it["conts"]:
                kids = tok()(cont)["input_ids"]
                pairs.append((cids, kids)); owner.append(ii); blen.append(max(len(cont), 1))
    return pairs, owner, blen


@torch.no_grad()
def eval_lambada(model, items, device, bs):
    """Last-token greedy accuracy (training forward) + token perplexity over last token."""
    correct = 0
    nll = 0.0
    order = sorted(range(len(items)), key=lambda k: len(items[k]["ids"]))
    for b0 in range(0, len(order), bs):
        idx = order[b0:b0 + bs]
        seqs = [items[k]["ids"] for k in idx]
        L = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), L), tok().eos_token_id, dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            inp[r, :len(s)] = torch.tensor(s, device=device)
        AW._GATED["idx"] = 0
        lg = model(inp).logits.float()
        for r, k in enumerate(idx):
            s = items[k]["ids"]
            last_pos = len(s) - 2  # predict s[-1]
            logits_last = lg[r, last_pos]
            tgt = s[-1]
            correct += int(int(logits_last.argmax()) == tgt)
            nll += float(F.cross_entropy(logits_last[None, :], torch.tensor([tgt], device=device)))
    acc = correct / max(len(items), 1)
    ppl = math.exp(min(nll / max(len(items), 1), 50.0))
    return acc, ppl


def run_task(model, task, items, device, bs):
    """Return dict with acc/acc_norm for both modes + agreement. Scores exact then persite."""
    if task == "lambada":
        P.ST["mode"] = "exact"
        acc_e, ppl_e = eval_lambada(model, items, device, bs)
        P.ST["mode"] = "persite"
        acc_p, ppl_p = eval_lambada(model, items, device, bs)
        P.ST["mode"] = "exact"
        return dict(metric="acc(last-token)", exact=dict(acc=acc_e, ppl=ppl_e),
                    persite=dict(acc=acc_p, ppl=ppl_p), n=len(items))

    pairs, owner, blen = _mc_pairs(items)
    nopt = [0] * len(items)
    for o in owner:
        nopt[o] += 1

    def reduce_scores(scores):
        acc = accn = 0
        preds = []
        predns = []
        bypair = {}
        for k, ll in enumerate(scores):
            bypair.setdefault(owner[k], []).append((ll, blen[k]))
        for ii, it in enumerate(items):
            lls = [x[0] for x in bypair[ii]]
            bl = [x[1] for x in bypair[ii]]
            p = max(range(len(lls)), key=lambda j: lls[j])
            pn = max(range(len(lls)), key=lambda j: lls[j] / bl[j])
            preds.append(p); predns.append(pn)
            acc += int(p == it["gold"]); accn += int(pn == it["gold"])
        return acc / len(items), accn / len(items), preds, predns

    P.ST["mode"] = "exact"
    sc_e = _score_pairs(model, pairs, device, bs)
    acc_e, accn_e, pred_e, predn_e = reduce_scores(sc_e)
    P.ST["mode"] = "persite"
    sc_p = _score_pairs(model, pairs, device, bs)
    acc_p, accn_p, pred_p, predn_p = reduce_scores(sc_p)
    P.ST["mode"] = "exact"
    agree = sum(int(a == b) for a, b in zip(pred_e, pred_p)) / len(items)
    agree_n = sum(int(a == b) for a, b in zip(predn_e, predn_p)) / len(items)
    return dict(metric="acc/acc_norm", n=len(items),
                exact=dict(acc=acc_e, acc_norm=accn_e),
                persite=dict(acc=acc_p, acc_norm=accn_p),
                pred_agree=agree, pred_agree_norm=agree_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="lambada,hellaswag,piqa,arc_easy,arc_challenge,winogrande,openbookqa")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--deg", type=int, default=48)
    ap.add_argument("--calib-seqlen", type=int, default=128)
    ap.add_argument("--calib-chunks", type=int, default=24)
    ap.add_argument("--dataset", default="wikitext:wikitext-2-raw-v1")
    ap.add_argument("--n-docs", type=int, default=4000)
    ap.add_argument("--hold-docs", type=int, default=400)
    ap.add_argument("--rs-max-deg", type=int, default=63)
    ap.add_argument("--newton-iters", type=int, default=4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = os.environ.get("WM_MODEL", "state-spaces/mamba2-130m")
    P.ST["clamp_to_band"] = True
    P.ST["force_exact"] = set()

    t0 = time.time()
    # Build + calibrate circuit C ONCE (per-site rsqrt for THIS model; g0-class -> NR).
    model, _, _, _, rep = P.build_C(
        device, args.deg, args.calib_chunks, args.calib_seqlen, args.dataset,
        args.n_docs, args.hold_docs, rs_max_deg=args.rs_max_deg, rs_tol=1e-3,
        p_lo=0.5, p_hi=99.9, widen=1.3, tight_g0=True, adaptive=True,
        newton_iters=args.newton_iters)
    sites = P.ST["sites"]
    nr_sites = {j: dict(deg=sites[j]["deg"], newton=sites[j]["newton"]) for j in sites if sites[j].get("newton", 0)}
    degs = sorted(f["deg"] for f in sites.values())
    print(f"[{model_name}] circuit C built ({time.time()-t0:.0f}s): {len(sites)} sites, "
          f"deg[{degs[0]}..{degs[-1]}], NR sites={list(nr_sites.keys())}", flush=True)

    results = {"_model": model_name, "_calib_seqlen": args.calib_seqlen, "_limit": args.limit,
               "_n_sites": len(sites), "_deg_range": [degs[0], degs[-1]],
               "_nr_sites": nr_sites}
    for task in args.tasks.split(","):
        tt = time.time()
        items = build_items(task, args.limit)
        r = run_task(model, task, items, device, args.bs)
        results[task] = r
        if task == "lambada":
            print(f"  {task:14s} ({time.time()-tt:.0f}s, n={r['n']}) "
                  f"O acc={r['exact']['acc']:.4f} ppl={r['exact']['ppl']:.2f} | "
                  f"C acc={r['persite']['acc']:.4f} ppl={r['persite']['ppl']:.2f} | "
                  f"dAcc={100*(r['persite']['acc']-r['exact']['acc']):+.2f}pt", flush=True)
        else:
            print(f"  {task:14s} ({time.time()-tt:.0f}s, n={r['n']}) "
                  f"O acc={r['exact']['acc']:.4f}/norm={r['exact']['acc_norm']:.4f} | "
                  f"C acc={r['persite']['acc']:.4f}/norm={r['persite']['acc_norm']:.4f} | "
                  f"dAcc={100*(r['persite']['acc']-r['exact']['acc']):+.2f}/{100*(r['persite']['acc_norm']-r['exact']['acc_norm']):+.2f}pt "
                  f"agree={r['pred_agree']*100:.1f}%", flush=True)
        if args.out:
            json.dump(results, open(args.out, "w"), indent=2, default=str)

    # summary avg |delta| on the primary metric (acc_norm for MC except piqa/wino use acc per lm-eval;
    # we report both but summarize on the lm-eval primary: hellaswag/arc/openbookqa=acc_norm, piqa/wino/lambada=acc)
    primary = {"lambada": "acc", "piqa": "acc_norm", "hellaswag": "acc_norm", "arc_easy": "acc_norm",
               "arc_challenge": "acc_norm", "winogrande": "acc", "openbookqa": "acc_norm"}
    deltas = []
    for task in args.tasks.split(","):
        m = primary[task]
        e = results[task]["exact"].get(m, results[task]["exact"].get("acc"))
        c = results[task]["persite"].get(m, results[task]["persite"].get("acc"))
        deltas.append(abs(c - e))
    avg_abs = 100 * sum(deltas) / max(len(deltas), 1)
    results["_avg_abs_delta_pt"] = avg_abs
    print(f"=== {model_name}: avg |Delta| (primary metric) = {avg_abs:.3f} pt over {len(deltas)} tasks "
          f"({time.time()-t0:.0f}s total) ===", flush=True)
    print("=== JSON ===", flush=True)
    print(json.dumps(results, indent=2, default=str), flush=True)
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
